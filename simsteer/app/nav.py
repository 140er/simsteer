"""Navigation-on-openpilot port.

openpilot's NOOP has three layers:
  1. Route source (Mapbox API in production, OSM-routing alternative).
  2. Maneuver queue — step-by-step list of (direction, distance) entries
     that count down with v_ego as the truck drives.
  3. Execution — at a trigger distance before each maneuver, fire the
     corresponding lane-change desire so the model commits to the
     correct lane for the turn / exit.

The current driving_policy.onnx public model does NOT accept nav
features as an input — comma 's recent split removed `nav_features`
and `nav_instructions` from the policy head. So "executing" a
maneuver in our port means issuing the same lane-change request as
the manual keys. DrivingModel converts its rising edge into one pulse;
the model decides when the maneuver ends.

Route source:
  - **ETS2**: the route the player set in the game, read from the game
    itself (`runtime/telemetry/ets2_route.py`) and turned into maneuvers
    by `core/route.py`. `RouteNavigator` below drives it: lane changes
    toward an exit or fork, and a speed cap for the road ahead.
    See docs/NAVIGATE.md.
  - **AC / Forza**: no nav data exposed at all.

Without a route the queue is populated by the user via global hotkeys
(PgUp = queue LEFT, PgDn = queue RIGHT, End = clear queue). The queue
auto-decrements each frame and fires lane-changes at the trigger
distance. A queued maneuver goes before the route.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from simsteer.core.route import Maneuver as RouteManeuver
from simsteer.core.route import Position, RouteGuide, RouteNode

# Default planning distance when the user queues a maneuver via the
# global hotkey (PageUp/PageDown). Set just above the trigger so the
# lane change fires within a couple seconds at normal driving speed —
# previously 250 m (= 5 s @ 50 km/h, easy to perceive as "doesn't
# work"). Bumping the queue further out is still possible by calling
# `nav.queue(direction, distance_m=...)` explicitly.
NAV_DEFAULT_DISTANCE_M = 180.0

# When the next maneuver's remaining distance drops below this, fire
# the lane-change desire. Below the openpilot DesireHelper trigger of
# `LANE_CHANGE_TIME_S * v_ego` (~50 m at highway). We use a fixed
# distance so it works at any speed.
NAV_TRIGGER_DISTANCE_M = 150.0

# How long the navigation request stays active. DrivingModel converts
# its rising edge into one pulse; a longer request adds no model input.
NAV_HOLD_S = 2.5

# How long after the trigger distance to keep the maneuver in the
# queue. Beyond this we assume the maneuver has been executed and pop
# it off, even if v_ego didn't quite drive past the planned point
# (game pause, going backward, etc).
NAV_EXPIRY_S = 30.0


class ManeuverDir(IntEnum):
    LEFT = 0
    RIGHT = 1


# Matches openpilot's desire indices (selfdrive/controls/lib/desire_helper.py).
_DESIRE_LANE_CHANGE_LEFT = 3
_DESIRE_LANE_CHANGE_RIGHT = 4


@dataclass
class Maneuver:
    direction: ManeuverDir
    distance_m: float          # remaining distance until execution
    fired: bool = False        # True once the lane-change request started
    fire_until_t: float = 0.0  # wall time the request expires
    age_s: float = 0.0         # seconds since added to queue


# Route guidance starts this long before a maneuver, and never later
# than the minimum distance: room for three lane changes on a motorway.
ROUTE_PREP_S = 45.0
ROUTE_PREP_MIN_M = 500.0
# Between two lane changes toward the same side: the first has to finish
# and the model has to see the next lane.
ROUTE_LANE_CHANGE_GAP_S = 8.0
# Within this distance of an exit or fork its lane opens, often only 40 to
# 90 m before the junction: a shorter spacing lets that last change through.
EXIT_LANE_WINDOW_M = 200.0
EXIT_LANE_GAP_S = 3.0
# A lane beside ours counts once the model has seen it this many frames
# in a row; a single frame is often a shoulder or a merging ramp.
LANE_SEEN_FRAMES = 2
# Braking the route speed cap plans with, and how far ahead it looks.
ROUTE_DECEL_MPS2 = 1.2
# Sideways acceleration the cap allows in a bend: a loaded truck, not a car.
ROUTE_LAT_ACCEL_MPS2 = 2.0
ROUTE_SPEED_HORIZON_M = 400.0
# The slowest the cap goes: the truck has to keep rolling through a turn.
ROUTE_MIN_SPEED_MPS = 3.0
# A junction turn is steered along the route, because the model does not
# turn off a road by itself: from this far before the junction ...
TURN_STEER_LEAD_M = 25.0
# ... handing over to the route within this distance, and back to the model
# over this distance after the junction.
TURN_STEER_BLEND_M = 8.0
TURN_STEER_TAIL_M = 15.0
# Aim this far ahead on the route (seconds of travel, within the limits).
TURN_LOOKAHEAD_S = 1.2
TURN_LOOKAHEAD_MIN_M = 6.0
TURN_LOOKAHEAD_MAX_M = 15.0
# The lane the truck holds through the turn is where it was when the
# turn began, within this much of the road's centre line.
TURN_MAX_OFFSET_M = 6.0
# The driving HUD names the next maneuver from this far.
ROUTE_CHIP_M = 2000.0

# A neighbouring lane: its far line is seen, about a lane away from the
# near one, at these distances ahead.
LANE_MIN_PROB = 0.5
LANE_MIN_WIDTH_M = 2.6
LANE_MAX_WIDTH_M = 5.5
LANE_CHECK_X = slice(4, 12)     # about 3 to 30 m ahead


def lanes_beside(lane_lines: np.ndarray, lane_lines_prob: np.ndarray) -> tuple[bool, bool]:
    """(left, right): whether the model sees a lane next to ours."""
    y = lane_lines[:, LANE_CHECK_X, 0].mean(axis=1)

    def lane(far: int, near: int) -> bool:
        width = abs(float(y[far] - y[near]))
        return bool(lane_lines_prob[far] > LANE_MIN_PROB and lane_lines_prob[near] > LANE_MIN_PROB
                    and LANE_MIN_WIDTH_M <= width <= LANE_MAX_WIDTH_M)
    return lane(0, 1), lane(3, 2)


class RouteNavigator:
    """Follows the game's route: which maneuver is next, the lane-change
    request toward it and the speed the road ahead allows."""

    def __init__(self, limit_speed: bool = False) -> None:
        self.limit_speed = limit_speed    # cap the speed for the route's bends
        self._generation: int | None = None
        self.guide: RouteGuide | None = None
        self.source_status = "no route"
        self.position: Position | None = None
        self.maneuver: RouteManeuver | None = None
        self.distance_m = math.inf        # to the start of `maneuver`
        self.speed_cap = math.inf
        # Steering along the route through a turn: curvature (1/m, left
        # positive) and how much of it to use, 0 = the model alone.
        self.steer_curvature = 0.0
        self.steer_weight = 0.0
        self._turn: RouteManeuver | None = None
        self._turn_offset = 0.0
        self.lane_changes = 0             # requests made, for diagnostics
        self._request: int | None = None
        self._request_until = 0.0
        self._last_request_t = -math.inf
        # Frames in a row with (positive) or without (negative) a lane
        # left / right of ours.
        self._seen = [0, 0]

    def set_route(self, generation: int, nodes: tuple[RouteNode, ...] | None,
                  status: str) -> None:
        self.source_status = status
        if generation == self._generation:
            return
        self._generation = generation
        try:
            self.guide = RouteGuide(nodes) if nodes else None
        except ValueError:
            self.guide = None
        self.position = self.maneuver = None
        self.distance_m = self.speed_cap = math.inf

    @property
    def active(self) -> bool:
        return self.position is not None

    def tick(self, pose: tuple[float, float, float, float] | None, v_ego: float, now_t: float,
             lanes: tuple[bool, bool], hold_s: float) -> int | None:
        """`pose` is the truck's (x, z, heading x, heading z); `lanes` whether
        the model sees a lane left and right of ours this frame. Returns the
        lane-change desire to request this frame, or None."""
        self._seen = [max(n, 0) + 1 if seen else min(n, 0) - 1
                      for n, seen in zip(self._seen, lanes)]
        lane = [n >= LANE_SEEN_FRAMES for n in self._seen]
        no_lane = [n <= -LANE_SEEN_FRAMES for n in self._seen]
        self.position = self.maneuver = None
        self.distance_m = self.speed_cap = math.inf
        self.steer_curvature = self.steer_weight = 0.0
        pos = self.guide.locate(*pose) if self.guide is not None and pose is not None else None
        if pos is None:
            self._request = self._turn = None
            return None
        self.position = pos
        if self.limit_speed:
            self.speed_cap = max(ROUTE_MIN_SPEED_MPS, self.guide.speed_cap(
                pos.s, ROUTE_LAT_ACCEL_MPS2, ROUTE_DECEL_MPS2, ROUTE_SPEED_HORIZON_M))
        self._steer_turn(pose, pos, v_ego)
        m = self.guide.next_maneuver(pos.s)
        if m is not None:
            self.maneuver = m
            self.distance_m = max(0.0, m.s_start - pos.s)

        if self._request is not None and now_t >= self._request_until:
            self._request = None
        # Keep to the maneuver's side from the preparation distance until
        # the route has left the junction: first the lanes of the road, then
        # the exit lane when it opens.
        gap = (EXIT_LANE_GAP_S if m is not None and m.kind in ("exit", "fork")
               and self.distance_m <= EXIT_LANE_WINDOW_M else ROUTE_LANE_CHANGE_GAP_S)
        if (m is not None and m.kind != "turn" and self._request is None
                and now_t >= self._last_request_t + gap
                and self.distance_m <= max(ROUTE_PREP_MIN_M, ROUTE_PREP_S * max(v_ego, 0.0))):
            toward = 0 if m.side == "left" else 1
            # An exit or fork: take every lane toward its side. Staying on
            # the road past a lane that leaves it: one lane over, and only
            # from the outer lane.
            if lane[toward] and (m.kind != "stay" or no_lane[1 - toward]):
                self._request = (_DESIRE_LANE_CHANGE_LEFT if m.side == "left"
                                 else _DESIRE_LANE_CHANGE_RIGHT)
                self._request_until = now_t + hold_s
                self._last_request_t = now_t
                self.lane_changes += 1
        return self._request

    def _steer_turn(self, pose: tuple[float, float, float, float], pos: Position,
                    v_ego: float) -> None:
        turn = self._turn
        if turn is None:
            turn = next((m for m in self.guide.maneuvers if m.kind == "turn"
                         and m.s_start - TURN_STEER_LEAD_M <= pos.s < m.s_end), None)
            if turn is None:
                return
            self._turn = turn
            self._turn_offset = min(max(pos.lateral, -TURN_MAX_OFFSET_M), TURN_MAX_OFFSET_M)
        elif pos.s >= turn.s_end + TURN_STEER_TAIL_M or pos.s < turn.s_start - 2 * TURN_STEER_LEAD_M:
            self._turn = None
            return
        rise = (pos.s - (turn.s_start - TURN_STEER_LEAD_M)) / TURN_STEER_BLEND_M
        fall = (turn.s_end + TURN_STEER_TAIL_M - pos.s) / TURN_STEER_TAIL_M
        self.steer_weight = min(max(min(rise, fall), 0.0), 1.0)
        lookahead = min(max(TURN_LOOKAHEAD_S * max(v_ego, 0.0), TURN_LOOKAHEAD_MIN_M),
                        TURN_LOOKAHEAD_MAX_M)
        self.steer_curvature = self.guide.pursuit_curvature(
            *pose, pos.s, lookahead, self._turn_offset)

    def hud_chip(self) -> str:
        """The next maneuver for the driving HUD, once it is within reach."""
        m = self.maneuver
        if m is None or self.distance_m > ROUTE_CHIP_M:
            return ""
        arrow = "←" if m.side == "left" else "→"
        return f"{arrow} {m.label()} {round(self.distance_m, -1):.0f} m"

    def hud_line(self) -> str:
        if self.guide is None:
            return f"NAV {self.source_status}"
        if self.position is None:
            return "NAV off route"
        parts = []
        if self.maneuver is not None:
            arrow = "←" if self.maneuver.side == "left" else "→"
            parts.append(f"NAV {arrow} {self.maneuver.label()} {self.distance_m:4.0f} m")
        else:
            parts.append("NAV follow the road")
        parts.append(f"dest {self.position.remaining / 1000:.1f} km")
        if math.isfinite(self.speed_cap) and self.speed_cap < 60.0:
            parts.append(f"cap {self.speed_cap * 3.6:.0f} km/h")
        if self._request is not None:
            parts.append("LANE " + ("←" if self._request == _DESIRE_LANE_CHANGE_LEFT else "→"))
        if self.steer_weight > 0.0:
            parts.append(f"TURN {self.steer_weight * 100:.0f}%")
        return "  ".join(parts)


class NavManager:
    """Holds a queue of pending maneuvers, counts them down with
    v_ego, and returns the active desire request (if any). DrivingModel
    converts request changes into rising-edge pulses."""

    def __init__(self,
                 trigger_distance_m: float = NAV_TRIGGER_DISTANCE_M,
                 hold_s: float = NAV_HOLD_S,
                 default_distance_m: float = NAV_DEFAULT_DISTANCE_M) -> None:
        self.trigger_distance_m = trigger_distance_m
        self.hold_s = hold_s
        self.default_distance_m = default_distance_m
        self._queue: list[Maneuver] = []
        self._dest_distance_m: float | None = None   # SCS nav distance, if any
        self._dest_time_s: float | None = None
        # Diagnostics
        self.last_fired_direction: ManeuverDir | None = None
        self.executed_count = 0

    # ----- queue management -----

    def queue(self, direction: ManeuverDir,
              distance_m: float | None = None) -> None:
        d = float(distance_m if distance_m is not None
                  else self.default_distance_m)
        self._queue.append(Maneuver(direction=direction, distance_m=d))

    def clear(self) -> None:
        self._queue.clear()
        self.last_fired_direction = None

    @property
    def queue_len(self) -> int:
        return len(self._queue)

    @property
    def next_maneuver(self) -> Maneuver | None:
        return self._queue[0] if self._queue else None

    # ----- destination info from telemetry (display only) -----

    def update_destination(self, distance_m: float | None,
                           time_s: float | None) -> None:
        self._dest_distance_m = distance_m
        self._dest_time_s = time_s

    @property
    def dest_distance_m(self) -> float | None:
        return self._dest_distance_m

    @property
    def dest_time_s(self) -> float | None:
        return self._dest_time_s

    # ----- per-frame tick -----

    def tick(self, v_ego: float, dt: float, now_t: float
             ) -> int | None:
        """Decrement the head-of-queue maneuver by v_ego * dt and
        determine whether to fire the lane-change desire this frame.

        Returns the active desire index this frame, or None. The caller
        chooses between navigation and manual requests; DrivingModel
        emits a pulse on a rising edge.
        """
        if not self._queue:
            return None
        m = self._queue[0]
        m.age_s += dt
        m.distance_m -= max(0.0, v_ego) * dt

        # Has the maneuver triggered?
        if not m.fired and m.distance_m <= self.trigger_distance_m:
            m.fired = True
            m.fire_until_t = now_t + self.hold_s
            self.last_fired_direction = m.direction

        # Keep the request active for the configured window. After the
        # window expires OR the maneuver ages out, pop it.
        if m.fired and now_t >= m.fire_until_t:
            self._queue.pop(0)
            self.executed_count += 1
            return None
        if m.age_s > NAV_EXPIRY_S:
            self._queue.pop(0)
            return None

        if m.fired:
            return (_DESIRE_LANE_CHANGE_LEFT if m.direction == ManeuverDir.LEFT
                    else _DESIRE_LANE_CHANGE_RIGHT)
        return None

    # ----- HUD helper -----

    def hud_line(self) -> str:
        parts: list[str] = []
        if self._queue:
            m = self._queue[0]
            dir_arrow = "←" if m.direction == ManeuverDir.LEFT else "→"
            state = " FIRING" if m.fired else ""
            parts.append(f"NAV next: {dir_arrow} {m.distance_m:5.0f} m"
                         f"  (queue {len(self._queue)}){state}")
        else:
            parts.append("NAV queue empty")
        if self._dest_distance_m is not None:
            parts.append(f"dest: {self._dest_distance_m/1000:.1f} km")
        if self._dest_time_s is not None:
            mins = int(self._dest_time_s // 60)
            parts.append(f"ETA {mins} min")
        if self.executed_count > 0:
            parts.append(f"done={self.executed_count}")
        return "  ".join(parts)
