"""Learn how much more steering curves need than the plan asks for.

The controller follows the plan's curvature. When that curvature reads
low (the model sees the truck slower than it is, or sees the lane
narrower than it is) or the truck delivers less than commanded, the truck
runs wide in every bend and settles at the offset where the plan's pull
back to the centre makes up the difference. Nothing in the curvature
loop can see that: commanded and driven curvature agree. Only the lane
offset shows it.

While engaged in a bend, this watches where the lane centre sits. If the
centre stays on the inside of the turn the truck is running wide, and
`learned_curve_gain` grows; if the centre stays on the outside the truck
is cutting in, and it shrinks. The controller multiplies its curvature
by that gain in bends only (`curve_weight`), so straights keep their
gain and stay calm, which a flat Authority cannot do.

The gain is an integral of the offset, but a multiplicative one: its
contribution fades with the curvature it scales, so nothing has to
unwind on the way out of a bend. It holds through anything that makes
the offset mean something else: entry and exit, lane changes, a
saturated axis, a driver override, low speed, unsure lane lines.

Only signs inside the model's own frame are used: a positive yaw turns
toward positive y in any right-handed frame, so the turn side is the
sign of the plan's curvature, whatever the game's conventions are.
"""

from __future__ import annotations

import math

import numpy as np

from simsteer.core.constants import T_IDXS, PlanField

MIN_SPEED_MPS = 8.0
# The bend must have lasted this long: before that the offset shows the
# turn-in timing, which is the anticipation learner's business.
SETTLE_S = 1.5
MIN_LANE_PROB = 0.5
# A lane read much narrower or wider than any road is not a lane.
LANE_WIDTH_M = (1.5, 6.0)
# Offsets inside this band are the line a driver would take anyway.
DEADBAND_M = 0.15
MAX_OFFSET_M = 1.0
# Gain per second per metre of offset beyond the deadband. A 1 m offset
# moves the gain by 0.04 a second: slower than the several seconds the
# offset itself takes to answer a gain change.
RATE_PER_M_S = 0.04
GAIN_MIN, GAIN_MAX = 0.8, 2.0

# The gain fades in over this band of upcoming curvature (1/m): radii of
# about 3300 m down to 1000 m. Below it the road is straight for steering.
CURVE_K_LO, CURVE_K_HI = 0.0003, 0.0010
# The plan's mean curvature over this horizon tells a bend from a
# correction: a return to the lane centre steers both ways and cancels.
AHEAD_S = 2.0

_T = np.asarray(T_IDXS, dtype=np.float64)


def curvature_ahead(plan: np.ndarray, speed: float) -> float:
    """Mean curvature of the plan over the next `AHEAD_S` seconds (1/m)."""
    yaw = float(np.interp(AHEAD_S, _T, plan[:, PlanField.EULER.start + 2]))
    return yaw / (max(speed, 1.0) * AHEAD_S)


def curve_weight(k_ahead: float) -> float:
    """0 on a straight, 1 in a bend."""
    return max(0.0, min(1.0, (abs(k_ahead) - CURVE_K_LO) / (CURVE_K_HI - CURVE_K_LO)))


def lane_centre(decoded) -> float | None:
    """The ego lane's centre at the truck, in the model's y (m), if sure."""
    lanes = getattr(decoded, "lane_lines", None)
    probs = getattr(decoded, "lane_lines_prob", None)
    if lanes is None or probs is None or len(probs) < 3:
        return None
    if min(float(probs[1]), float(probs[2])) < MIN_LANE_PROB:
        return None
    a, b = float(lanes[1, 0, 0]), float(lanes[2, 0, 0])
    if not (math.isfinite(a) and math.isfinite(b)
            and LANE_WIDTH_M[0] <= abs(a - b) <= LANE_WIDTH_M[1]):
        return None
    return (a + b) / 2


class CurveGainLearner:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._in_bend_s = 0.0
        self._turn = 0
        self.last_outside_m: float | None = None
        self.last_reason = "idle"

    def reset(self) -> None:
        self._in_bend_s = 0.0
        self._turn = 0
        self.last_outside_m = None
        self.last_reason = "idle"

    def update(self, *, dt: float, decoded, speed: float | None, engaged: bool,
               lane_change: bool, saturated: bool) -> bool:
        """Feed one control tick. Returns True when the gain moved."""
        if not (math.isfinite(dt) and dt > 0):
            return False
        reason = ""
        if not getattr(self.cfg, "auto_curve_gain", False):
            reason = "off"
        elif not engaged:
            reason = "disengaged"
        elif speed is None or not math.isfinite(speed) or speed < MIN_SPEED_MPS:
            reason = "slow"
        elif lane_change:
            reason = "lc"
        elif saturated:
            reason = "sat"
        if reason:
            self.reset()
            self.last_reason = reason
            return False
        k_ahead = curvature_ahead(decoded.plan, speed)
        turn = 1 if k_ahead > 0 else -1
        if curve_weight(k_ahead) < 1.0 or turn != self._turn:
            self._in_bend_s, self._turn = 0.0, turn
            self.last_outside_m, self.last_reason = None, "straight"
            return False
        self._in_bend_s += dt
        centre = lane_centre(decoded)
        if centre is None:
            self.last_outside_m, self.last_reason = None, "no-lane"
            return False
        # The centre on the turn's side means the truck is on the outside.
        outside = centre * turn
        self.last_outside_m = outside
        if self._in_bend_s < SETTLE_S:
            self.last_reason = "entry"
            return False
        error = max(-MAX_OFFSET_M, min(MAX_OFFSET_M, outside))
        error = math.copysign(max(0.0, abs(error) - DEADBAND_M), error)
        self.last_reason = "" if error else "centred"
        current = self.cfg.learned_curve_gain
        new = max(GAIN_MIN, min(GAIN_MAX, current + RATE_PER_M_S * error * dt))
        if new == current:
            return False
        self.cfg.learned_curve_gain = new
        return True
