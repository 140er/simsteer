"""Set speed for the truck's speed cap: slider, in-game cruise, or posted limit.

Pure logic only. The loop is meant to call `SetSpeed.update` once per frame
and write `cap_mps` into the controller's `max_speed_mps`, the same field
the tuner's Max slider writes. Everything here is m/s; km/h and mph exist
only as conversion helpers for the HUD and for settings.

Safety rules:
  * The slider cap is the hard ceiling; no mode ever exceeds it.
  * Anything unreadable (None, 0, negative, NaN, inf) falls back to the
    slider cap. It never becomes 0 and never raises.
  * The cap rises slowly and falls quickly, so a new posted limit never
    makes the truck surge, while a lower one eases it down promptly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Mode = Literal["manual", "cruise", "limit"]
MODES: tuple[str, ...] = ("manual", "cruise", "limit")

KMH_PER_MPS = 3.6
MPH_PER_MPS = 3600.0 / 1609.344

# The tuner's Max slider bottoms out at 5 m/s; the follow modes never ask
# for less than that, so a 20 km/h zone cannot stall the truck.
MIN_CAP_MPS = 5.0
# Used only when the slider value itself is unusable (ControllerConfig default).
DEFAULT_SLIDER_CAP_MPS = 25.0

# Ramp limits, m/s per second. Rising is gentle (a posted limit that jumps
# up is not an invitation to floor it); falling is quick enough to be down
# at a new, lower limit within a few seconds. At 1.0 a 50 -> 90 km/h climb
# takes about 11 s; 0.28 would stretch it to about 40 s.
RISE_MPS2 = 1.0
FALL_MPS2 = 4.0
# A stalled frame (loading screen, paused loop) must not buy a big step.
MAX_DT_S = 0.5


def kmh_to_mps(kmh: float) -> float:
    return kmh / KMH_PER_MPS


def mps_to_kmh(mps: float) -> float:
    return mps * KMH_PER_MPS


def mph_to_mps(mph: float) -> float:
    return mph / MPH_PER_MPS


def mps_to_mph(mps: float) -> float:
    return mps * MPH_PER_MPS


def to_units(mps: float, units: str = "kmh") -> float:
    return mps_to_mph(mps) if units == "mph" else mps_to_kmh(mps)


def _positive(value) -> float | None:
    """A usable speed, or None for missing / zero / negative / non-finite."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _finite(value, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


@dataclass(frozen=True)
class CapResult:
    cap_mps: float
    reason: str


def _signed(value: float) -> str:
    return f"{value:+.0f}" if round(value) else ""


def target_cap(
    mode: str,
    slider_cap_mps,
    offset_mps=0.0,
    limit_mps=None,
    cruise_mps=None,
    cruise_active=None,
    units: str = "kmh",
) -> tuple[float, str]:
    """Unramped, unclamped target and the HUD reason for it.

    `limit_mps`: None = unreadable, 0 = the road has no limit.
    `cruise_mps` / `cruise_active`: None = unreadable.
    """
    slider = _positive(slider_cap_mps) or DEFAULT_SLIDER_CAP_MPS
    if mode == "cruise":
        cruise = _positive(cruise_mps)
        if cruise_active is None or cruise is None:
            return slider, "cruise n/a: slider"
        if not cruise_active:
            return slider, "cruise off: slider"
        return cruise, f"cruise {to_units(cruise, units):.0f}"
    if mode == "limit":
        if limit_mps is not None and _finite(limit_mps, -1.0) == 0:
            return slider, "no limit: slider"
        limit = _positive(limit_mps)
        if limit is None:
            return slider, "limit n/a: slider"
        offset = _finite(offset_mps)
        shown = _signed(to_units(offset, units))
        text = f"limit {to_units(limit, units):.0f}" + (f" {shown}" if shown else "")
        return limit + offset, text
    return slider, "slider"


def ramp_cap(
    previous: float,
    target: float,
    dt: float,
    rise_mps2: float = RISE_MPS2,
    fall_mps2: float = FALL_MPS2,
) -> float:
    """Move `previous` toward `target` by at most the rise/fall rate."""
    dt = min(max(_finite(dt), 0.0), MAX_DT_S)
    if target >= previous:
        return min(target, previous + rise_mps2 * dt)
    return max(target, previous - fall_mps2 * dt)


def effective_cap(
    mode: str,
    slider_cap_mps,
    dt: float,
    previous_cap_mps=None,
    offset_mps=0.0,
    limit_mps=None,
    cruise_mps=None,
    cruise_active=None,
    min_cap_mps: float = MIN_CAP_MPS,
    units: str = "kmh",
) -> CapResult:
    """The speed cap for this frame.

    Manual mode and the first call (no `previous_cap_mps`) are not ramped:
    the slider is the player's own setting and applies at once. The result
    is clamped to [min_cap, slider]; the slider always wins over the floor.
    """
    slider = _positive(slider_cap_mps) or DEFAULT_SLIDER_CAP_MPS
    target, reason = target_cap(
        mode, slider, offset_mps, limit_mps, cruise_mps, cruise_active, units
    )
    previous = _positive(previous_cap_mps)
    cap = target
    if mode in ("cruise", "limit") and previous is not None:
        cap = ramp_cap(previous, target, dt)
    floor = min(max(_finite(min_cap_mps, MIN_CAP_MPS), 0.0), slider)
    clamped = min(max(cap, floor), slider)
    if mode in ("cruise", "limit") and not reason.endswith(": slider"):
        if target > slider:
            reason += " (max)"
        elif target < floor:
            reason += " (min)"
    return CapResult(clamped, reason)


class SetSpeed:
    """Per-frame wrapper that remembers the previous cap for the ramp."""

    def __init__(self) -> None:
        self._cap: float | None = None

    @property
    def cap_mps(self) -> float | None:
        return self._cap

    def reset(self) -> None:
        self._cap = None

    def update(self, mode: str, slider_cap_mps, dt: float, **inputs) -> CapResult:
        result = effective_cap(
            mode, slider_cap_mps, dt, previous_cap_mps=self._cap, **inputs
        )
        self._cap = result.cap_mps
        return result


def chip_text(cap_mps: float, units: str = "kmh") -> str:
    """HUD chip text, for example "SET 80"."""
    return f"SET {to_units(cap_mps, units):.0f}"
