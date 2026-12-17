"""Blinker-confirmed lane change: edge, hold and cooldown logic.

The player flicks the in-game indicator and keeps it on for a moment; this
asks for the same lane-change pulse as the NumPad 4 / 6 hotkeys. The state
machine is pure: it takes plain per-tick values (no telemetry, settings or
loop objects) and answers with the desire index to request, or None.

Whoever wires it up passes the returned index to
``ManualLaneChange.request(index, now, hold_s)``; ``lane_change_active``
should be that object's ``active`` flag so a request is never stacked on a
running lane change. Driving side is irrelevant: left is always desire 3 and
right is always desire 4, exactly like the hotkeys.

Request rules (all must hold):

* ``enabled`` (opt-in, default off), ``engaged`` and ``calibrated``;
* speed at or above ``MIN_SPEED_MPS`` so junctions and roundabouts never
  trigger;
* the signal on continuously for ``HOLD_S`` after its rising edge;
* exactly one request per rising edge: after a request, or after any gate
  blocked the edge, the signal must go off before another can start;
* not within ``COOLDOWN_S`` of the previous request, and not while a lane
  change is active or the player is steering by hand.

A signal that is already on when the gates open (for example a roundabout
signal still on after the speed rises) is never a request: the edge itself
must happen while every gate is open.
"""

from __future__ import annotations

from dataclasses import dataclass

# Desire indices of the model's lane-change inputs, as accepted by
# ManualLaneChange.request (simsteer/core/lane_change.py allows only 3 and 4).
DESIRE_LANE_CHANGE_LEFT = 3
DESIRE_LANE_CHANGE_RIGHT = 4

# Below 50 km/h the player is in town, at a junction or in a roundabout, where
# the indicator means a turn, not a lane change.
MIN_SPEED_MPS = 50.0 / 3.6

# The signal must stay on this long before one request. Long enough that a
# flick for a turn or a corrected mis-press does nothing.
HOLD_S = 0.8

# Quiet time after a request. Longer than a typical lane change so the signal
# of the lane change just made cannot start another.
COOLDOWN_S = 8.0

# Largest gap between two ticks that still counts as "continuously on". A
# longer stall (paused loop, lost frames) restarts the edge detection, so a
# signal seen on before and after a stall is not trusted to have stayed on.
MAX_TICK_GAP_S = 0.5

# Float slack so a hold of exactly HOLD_S at a tick time such as 1.8 - 1.0
# still counts.
_EPS = 1e-9

# States.
DISABLED = "disabled"
IDLE = "idle"
ARMED = "armed"          # signal on, hold timer running
REQUESTED = "requested"  # this tick asked for a lane change
COOLDOWN = "cooldown"    # after a request, ignoring new edges
BLOCKED = "blocked"      # a gate or an unusable signal ignores the signal


@dataclass(frozen=True)
class BlinkerDecision:
    requested_desire: int | None  # 3 (left), 4 (right) or None
    state: str
    reason: str


class BlinkerLaneChange:
    def __init__(self) -> None:
        self._last_t: float | None = None
        self._side: int | None = None        # desire of the signal being tracked
        self._edge_t = 0.0
        self._armed = False
        self._latched = False                # signal on, not usable until it goes off
        self._prev_off = False               # signal was seen off on the previous tick
        self._cooldown_until = float("-inf")

    def reset(self) -> None:
        """Forget the signal history (not the cooldown)."""
        self._side = None
        self._armed = False
        self._latched = False
        self._prev_off = False

    def update(
        self,
        t: float,
        *,
        engaged: bool,
        calibrated: bool,
        speed_mps: float,
        blinker_left: bool | None,
        blinker_right: bool | None,
        manual_override: bool,
        lane_change_active: bool,
        enabled: bool = False,
    ) -> BlinkerDecision:
        last_t, self._last_t = self._last_t, t
        if not enabled:
            self.reset()
            return BlinkerDecision(None, DISABLED, "disabled")

        if last_t is not None and not 0.0 <= t - last_t <= MAX_TICK_GAP_S:
            # A stall while the signal was off still leaves it off.
            was_off = self._prev_off
            self.reset()
            self._prev_off = was_off

        # Hazard lights or an unreadable signal: ignore and start over.
        if blinker_left is None or blinker_right is None:
            self.reset()
            return BlinkerDecision(None, BLOCKED, "signal unreadable")
        if blinker_left and blinker_right:
            self.reset()
            return BlinkerDecision(None, BLOCKED, "hazard lights")

        side = (
            DESIRE_LANE_CHANGE_LEFT if blinker_left
            else DESIRE_LANE_CHANGE_RIGHT if blinker_right
            else None
        )
        if side is None:
            cancelled = self._armed
            self._side = None
            self._armed = False
            self._latched = False
            self._prev_off = True
            if t < self._cooldown_until:
                return BlinkerDecision(None, COOLDOWN, "cooldown")
            return BlinkerDecision(
                None, IDLE, "hold cancelled" if cancelled else "signal off"
            )

        block = self._gate_reason(
            engaged, calibrated, speed_mps, manual_override, lane_change_active
        )

        if self._side != side:
            # Rising edge (or a direct left/right swap, which needs an off first).
            rising = self._prev_off and self._side is None
            self._side = side
            self._armed = False
            self._prev_off = False
            if not rising:
                self._latched = True
                return BlinkerDecision(None, BLOCKED, "signal already on")
            if block is None and t < self._cooldown_until:
                block = "cooldown"
            if block is not None:
                self._latched = True
                return self._blocked(t, block)
            self._latched = False
            self._armed = True
            self._edge_t = t
            return BlinkerDecision(None, ARMED, "hold started")

        # Same signal as the previous tick.
        if self._latched:
            return self._blocked(t, block or "wait for signal off")
        if block is not None:
            self._armed = False
            self._latched = True
            return self._blocked(t, block)
        if t - self._edge_t + _EPS >= HOLD_S:
            self._armed = False
            self._latched = True  # one request per edge
            self._cooldown_until = t + COOLDOWN_S
            return BlinkerDecision(side, REQUESTED, "hold complete")
        return BlinkerDecision(None, ARMED, "holding")

    def _blocked(self, t: float, reason: str) -> BlinkerDecision:
        state = COOLDOWN if reason == "cooldown" or (
            reason == "wait for signal off" and t < self._cooldown_until
        ) else BLOCKED
        return BlinkerDecision(None, state, reason)

    @staticmethod
    def _gate_reason(engaged, calibrated, speed_mps, manual_override,
                     lane_change_active) -> str | None:
        if not engaged:
            return "not engaged"
        if not calibrated:
            return "not calibrated"
        if not speed_mps >= MIN_SPEED_MPS:  # also rejects NaN
            return "below speed gate"
        if manual_override:
            return "manual override"
        if lane_change_active:
            return "lane change active"
        return None


def hud_hint(state: str) -> str | None:
    """Short HUD text for a state, or None when nothing should be shown."""
    if state == ARMED:
        return "Lane change armed"
    if state == REQUESTED:
        return "Lane change"
    return None
