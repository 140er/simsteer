"""The game's GPS route as geometry: where the truck is on it, which
maneuvers lie ahead and how fast the road ahead can be driven.

Plain math on the nodes `runtime/telemetry/ets2_route.py` reads from the
game. Coordinates are the game's ground plane: x east, z south, metres.
With z pointing south a positive cross product is a turn to the right.
See docs/NAVIGATE.md.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

LINK_ROAD = 3      # map item types of the piece between two route nodes
LINK_PREFAB = 4    # a junction piece: the only place a route can branch

TURN_MIN_ANGLE = math.radians(35.0)
# Another way out counts as "going the same way" within this angle of the
# way in. Oncoming carriageways and joining ramps fall outside it.
BRANCH_MAX_ANGLE = math.radians(60.0)
# Ways out closer together than this are lanes of one road, not a choice.
BRANCH_MIN_SEPARATION_M = 1.5
# The centre line of the road that carries on moves at least this far
# sideways when one of its lanes leaves with the exit.
LANE_DROP_MIN_SHIFT_M = 2.0
# Two ways out within this angle of each other run side by side.
SAME_DIRECTION_ANGLE = math.radians(5.0)
SAMPLE_STEP_M = 4.0
# The truck is looked for around where it was last (samples back and
# ahead); farther off than this, on the whole route.
NEAR_BACK, NEAR_AHEAD = 15, 60
NEAR_MAX_OFF_M = 20.0
# Farther than this from the route the game is about to re-route.
OFF_ROUTE_M = 40.0


@dataclass(frozen=True)
class RouteNode:
    x: float
    z: float
    dx: float              # unit direction of travel along the route
    dz: float
    dist_to_end: float     # the game's own figure, metres
    uid: int = 0
    link: int = 0          # piece from this node to the next one
    # Other nodes of that piece when it is a prefab, each as
    # (x, z, dx, dz) with the direction pointing out of the prefab.
    branches: tuple[tuple[float, float, float, float], ...] = ()


@dataclass(frozen=True)
class Maneuver:
    kind: str        # "exit", "fork", "turn" or "stay" (on the road, off its exit lane)
    side: str        # "left" or "right"
    s_start: float   # route distance where the junction piece begins
    s_end: float     # ... and where the route leaves it
    angle: float     # heading change through it, radians, right positive

    def label(self) -> str:
        if self.kind in ("fork", "stay"):
            return f"keep {self.side}"
        return f"{self.kind} {self.side}"


@dataclass(frozen=True)
class Position:
    s: float            # distance driven along the route, metres
    lateral: float      # metres right of the route's centre line
    heading_err: float  # truck heading minus route heading, right positive
    remaining: float    # to the destination, as the game's route advisor counts it


def _cross(ax: float, az: float, bx: float, bz: float) -> float:
    return ax * bz - az * bx


def _angle(ax: float, az: float, bx: float, bz: float) -> float:
    """Signed angle from a to b, right positive."""
    return math.atan2(_cross(ax, az, bx, bz), ax * bx + az * bz)


def classify(entry: RouteNode, leave: RouteNode) -> tuple[str, str, float] | None:
    """What the route does in the prefab between `entry` and `leave`:
    (kind, side, angle), or None when it just carries on."""
    ex, ez = entry.dx, entry.dz
    angle = _angle(ex, ez, leave.dx, leave.dz)

    def offset(x: float, z: float) -> float:
        return _cross(ex, ez, x - entry.x, z - entry.z)

    def ahead(x: float, z: float) -> float:
        return ex * (x - entry.x) + ez * (z - entry.z)

    if not entry.branches:
        return None
    if abs(angle) >= TURN_MIN_ANGLE:
        return "turn", "right" if angle > 0 else "left", angle

    route_off = offset(leave.x, leave.z)
    others = []
    for bx, bz, bdx, bdz in entry.branches:
        b_angle = _angle(ex, ez, bdx, bdz)
        if abs(b_angle) > BRANCH_MAX_ANGLE or ahead(bx, bz) <= 0.0:
            continue
        b_off = offset(bx, bz)
        if abs(b_off - route_off) < BRANCH_MIN_SEPARATION_M:
            continue
        others.append((abs(b_angle), abs(b_off), b_off))
    if not others:
        return None
    # Against the straightest other way out. A carriageway's centre line
    # shifts sideways where a lane is added or dropped, so it is the angle
    # that tells the road that carries on from the one that leaves it.
    other_angle, _, other_off = min(others)
    side = "right" if route_off > other_off else "left"
    if abs(angle) + SAME_DIRECTION_ANGLE < other_angle:
        # The route is the road that carries on. Where its centre line
        # steps away from the road that leaves, the outer lane leaves with
        # it: stay out of that lane.
        if abs(route_off) >= LANE_DROP_MIN_SHIFT_M and (route_off > 0) == (side == "right"):
            return "stay", side, angle
        return None
    if other_angle + SAME_DIRECTION_ANGLE < abs(angle):
        return "exit", side, angle        # the other road carries on, we leave it
    return "fork", side, angle            # both carry on side by side: a split


class RouteGuide:
    """One route, sampled every few metres along a Hermite curve through
    its nodes (the curve the game itself lays roads on)."""

    def __init__(self, nodes: list[RouteNode] | tuple[RouteNode, ...]) -> None:
        if len(nodes) < 2:
            raise ValueError("a route needs at least two nodes")
        self.nodes = tuple(nodes)
        xs: list[np.ndarray] = []
        zs: list[np.ndarray] = []
        node_at = [0]                       # sample index of every node
        for a, b in zip(self.nodes, self.nodes[1:]):
            chord = math.hypot(b.x - a.x, b.z - a.z)
            n = int(min(max(math.ceil(chord / SAMPLE_STEP_M), 2), 128))
            t = np.linspace(0.0, 1.0, n + 1)[:-1]
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            xs.append(h00 * a.x + h10 * chord * a.dx + h01 * b.x + h11 * chord * b.dx)
            zs.append(h00 * a.z + h10 * chord * a.dz + h01 * b.z + h11 * chord * b.dz)
            node_at.append(node_at[-1] + n)
        last = self.nodes[-1]
        self._x = np.concatenate(xs + [np.array([last.x])])
        self._z = np.concatenate(zs + [np.array([last.z])])
        seg = np.hypot(np.diff(self._x), np.diff(self._z))
        self._s = np.concatenate(([0.0], np.cumsum(seg)))
        seg = np.maximum(seg, 1e-6)
        self._tx = np.diff(self._x) / seg
        self._tz = np.diff(self._z) / seg
        self.length = float(self._s[-1])
        self.node_s = tuple(float(self._s[i]) for i in node_at)
        self._node_remaining = tuple(n.dist_to_end for n in self.nodes)
        # Curvature at the joints between samples, right positive.
        turn = np.arctan2(self._tx[:-1] * self._tz[1:] - self._tz[:-1] * self._tx[1:],
                          self._tx[:-1] * self._tx[1:] + self._tz[:-1] * self._tz[1:])
        self._k = np.concatenate(([0.0], turn / np.maximum(0.5 * (seg[:-1] + seg[1:]), 1e-3), [0.0]))
        # Inside a junction piece the curve through the nodes is not the
        # road: the nodes sit on the centre of whatever road ends there,
        # so the curve wiggles sideways where the road does not. Count
        # only the heading change, spread over the piece.
        for i, node in enumerate(self.nodes[:-1]):
            if node.link == LINK_PREFAB:
                a, b = node_at[i], node_at[i + 1]
                nxt = self.nodes[i + 1]
                length = max(float(self._s[b] - self._s[a]), 1.0)
                self._k[a:b + 1] = _angle(node.dx, node.dz, nxt.dx, nxt.dz) / length
        self.maneuvers = self._find_maneuvers()
        self._near = 0

    def _find_maneuvers(self) -> tuple[Maneuver, ...]:
        found = []
        for i, node in enumerate(self.nodes[:-1]):
            if node.link != LINK_PREFAB:
                continue
            what = classify(node, self.nodes[i + 1])
            if what is not None:
                found.append(Maneuver(what[0], what[1], self.node_s[i],
                                      self.node_s[i + 1], what[2]))
        return tuple(found)

    def locate(self, x: float, z: float, hx: float, hz: float) -> Position | None:
        """Project the truck (position and unit heading) on the route."""
        # The truck moves a metre or two between calls: look around the last
        # hit first, and over the whole route only when that fails.
        hit = self._project(x, z, hx, hz, max(0, self._near - NEAR_BACK),
                            min(len(self._tx), self._near + NEAR_AHEAD))
        if hit is None or hit[3] > NEAR_MAX_OFF_M:
            hit = self._project(x, z, hx, hz, 0, len(self._tx))
        if hit is None or hit[3] > OFF_ROUTE_M:
            return None
        i, lateral, s, _ = hit
        self._near = i
        # The game counts distance on its own scale (a city is drawn larger
        # than the country around it): show the driver the game's figure.
        remaining = float(np.interp(s, self.node_s, self._node_remaining))
        return Position(s, lateral, _angle(self._tx[i], self._tz[i], hx, hz), remaining)

    def _project(self, x: float, z: float, hx: float, hz: float, lo: int,
                 hi: int) -> tuple[int, float, float, float] | None:
        """(sample, metres right of the route, route distance, metres away)."""
        if hi <= lo:
            return None
        px = x - self._x[lo:hi]
        pz = z - self._z[lo:hi]
        tx = self._tx[lo:hi]
        tz = self._tz[lo:hi]
        seg = self._s[lo + 1:hi + 1] - self._s[lo:hi]
        along = np.clip(px * tx + pz * tz, 0.0, seg)
        d2 = (px - along * tx) ** 2 + (pz - along * tz) ** 2
        # A route can pass itself closely (a loop ramp, the other
        # carriageway): only where it runs the way the truck is facing.
        d2 = np.where(tx * hx + tz * hz > 0.0, d2, np.inf)
        if not np.isfinite(d2.min()):
            return None
        j = int(np.argmin(d2))
        i = lo + j
        return (i, float(tx[j] * pz[j] - tz[j] * px[j]), float(self._s[i] + along[j]),
                math.sqrt(float(d2[j])))

    def next_maneuver(self, s: float) -> Maneuver | None:
        for m in self.maneuvers:
            if m.s_end > s:
                return m
        return None

    def speed_cap(self, s: float, max_lat_accel: float, decel: float,
                  horizon_m: float = 400.0) -> float:
        """Fastest speed now that still makes every bend of the route within
        `horizon_m`, braking at `decel`. inf when nothing ahead limits it."""
        i = min(max(bisect_right(self._s, s) - 1, 0), len(self._s) - 1)
        j = min(bisect_right(self._s, s + horizon_m), len(self._s))
        if j <= i:
            return math.inf
        k = np.abs(self._k[i:j])
        d = np.maximum(self._s[i:j] - s, 0.0)
        v2 = max_lat_accel / np.maximum(k, 1e-6) + 2.0 * decel * d
        return float(math.sqrt(float(v2.min())))

    def pursuit_curvature(self, x: float, z: float, hx: float, hz: float, s: float,
                          lookahead_m: float, offset_m: float) -> float:
        """Curvature (1/m, left positive like the model's plan) of the arc
        from the truck to the route point `lookahead_m` ahead, with the
        route shifted `offset_m` to the right: the lane the truck is in."""
        at = min(s + lookahead_m, self.length)
        i = min(max(bisect_right(self._s, at) - 1, 0), len(self._tx) - 1)
        px = float(np.interp(at, self._s, self._x)) - offset_m * float(self._tz[i])
        pz = float(np.interp(at, self._s, self._z)) + offset_m * float(self._tx[i])
        ahead = (px - x) * hx + (pz - z) * hz
        right = _cross(hx, hz, px - x, pz - z)
        d2 = ahead * ahead + right * right
        return -2.0 * right / d2 if d2 > 1.0 else 0.0
