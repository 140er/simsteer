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
# How far a way out may sit off the entry axis and still be "straight on".
STRAIGHT_MAX_OFFSET_M = 3.0
# One radian of heading change weighs as much as this many metres sideways
# when picking the straightest way out.
ANGLE_WEIGHT_M = 20.0
SAMPLE_STEP_M = 4.0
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
    kind: str        # "exit", "fork" or "turn"
    side: str        # "left" or "right"
    s_start: float   # route distance where the junction piece begins
    s_end: float     # ... and where the route leaves it
    angle: float     # heading change through it, radians, right positive

    def label(self) -> str:
        if self.kind == "fork":
            return f"keep {self.side}"
        return f"{self.kind} {self.side}"


@dataclass(frozen=True)
class Position:
    s: float            # distance driven along the route, metres
    lateral: float      # metres right of the route's centre line
    heading_err: float  # truck heading minus route heading, right positive
    remaining: float    # metres to the destination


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
    route_dev = abs(route_off) + ANGLE_WEIGHT_M * abs(angle)
    others = []
    for bx, bz, bdx, bdz in entry.branches:
        b_angle = _angle(ex, ez, bdx, bdz)
        if abs(b_angle) > BRANCH_MAX_ANGLE or ahead(bx, bz) <= 0.0:
            continue
        b_off = offset(bx, bz)
        if abs(b_off - route_off) < BRANCH_MIN_SEPARATION_M:
            continue
        others.append((abs(b_off) + ANGLE_WEIGHT_M * abs(b_angle), b_off))
    if not others:
        return None
    best_dev, best_off = min(others)
    if route_dev <= best_dev and abs(route_off) <= STRAIGHT_MAX_OFFSET_M:
        return None                       # the route is the way straight on
    side = "right" if route_off > best_off else "left"
    # The other road carries straight on: we leave it. Otherwise both bend
    # away and it is a split.
    kind = "exit" if route_dev > best_dev and best_dev <= STRAIGHT_MAX_OFFSET_M else "fork"
    return kind, side, angle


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
        # Curvature at the joints between samples, right positive.
        turn = np.arctan2(self._tx[:-1] * self._tz[1:] - self._tz[:-1] * self._tx[1:],
                          self._tx[:-1] * self._tx[1:] + self._tz[:-1] * self._tz[1:])
        self._k = np.concatenate(([0.0], turn / np.maximum(0.5 * (seg[:-1] + seg[1:]), 1e-3), [0.0]))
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
        lo = max(0, self._near - 50)
        hi = min(len(self._tx), self._near + 400)
        hit = self._project(x, z, lo, hi)
        if hit is None or abs(hit[1]) > OFF_ROUTE_M:
            hit = self._project(x, z, 0, len(self._tx))
        if hit is None or abs(hit[1]) > OFF_ROUTE_M:
            return None
        i, lateral, s = hit
        self._near = i
        return Position(s, lateral, _angle(self._tx[i], self._tz[i], hx, hz), self.length - s)

    def _project(self, x: float, z: float, lo: int, hi: int) -> tuple[int, float, float] | None:
        if hi <= lo:
            return None
        px = x - self._x[lo:hi]
        pz = z - self._z[lo:hi]
        tx = self._tx[lo:hi]
        tz = self._tz[lo:hi]
        seg = self._s[lo + 1:hi + 1] - self._s[lo:hi]
        along = np.clip(px * tx + pz * tz, 0.0, seg)
        d2 = (px - along * tx) ** 2 + (pz - along * tz) ** 2
        j = int(np.argmin(d2))
        i = lo + j
        return i, float(tx[j] * pz[j] - tz[j] * px[j]), float(self._s[i] + along[j])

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
