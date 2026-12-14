"""Last-line clamp for values written to a virtual device."""
from __future__ import annotations

import math


def clamp_unit(x: float, lo: float, hi: float) -> float:
    """Clamp `x` to [lo, hi]; NaN and inf become 0.0 (centered stick,
    released pedal) instead of full lock or full throttle, which is what
    `max(lo, min(hi, nan))` returns."""
    x = float(x)
    if not math.isfinite(x):
        return 0.0
    return max(lo, min(hi, x))
