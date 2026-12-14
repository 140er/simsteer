"""Load-aware longitudinal tuning: a hitched, loaded trailer drives heavier.

A conservative lookup, not a physics model. Cargo mass maps to a load
factor in 0..1, which is low-passed so hitching never steps the config,
and the factor scales a whitelist of longitudinal ControllerConfig
fields: follow farther back, keep a bigger minimum gap, brake for
a lead earlier and take corners slower. Lateral fields and the speed cap
are never touched.

Limitation: the SCS telemetry map only provides the job's cargo mass. It
has no trailer chassis mass, so an empty trailer is a fixed small bonus
and a trailer with unreadable mass counts as neutral.

The caller owns the baseline (a driving-style preset or the user's own
values). `apply` always computes from that baseline, so calling it every
tick does not compound, and `restore` puts the baseline back exactly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from simsteer.core.control import ControllerConfig

# Cargo mass (kg) -> load factor. Piecewise linear, flat above the last
# point. 0 is no cargo, 1 is the heaviest (about 30 t of cargo is a
# fully loaded 40 t rig once the trailer chassis is added). Steeper at
# the low end: the first tonnes change little, the last ones a lot.
_MASS_KG = (0.0, 5000.0, 10000.0, 15000.0, 20000.0, 25000.0, 30000.0)
_LOAD = (0.0, 0.15, 0.35, 0.55, 0.75, 0.9, 1.0)

# A hitched trailer with no cargo still weighs and swings behind the
# cab. Telemetry has no chassis mass, so this is a fixed share of the
# full effect (and the floor below which cargo adds on top).
EMPTY_TRAILER_LOAD = 0.1

# Time constant (s) of the load low-pass. Hitching, unhitching or a
# cargo change reaches 63 % of its effect after this long, so the
# config moves a few hundredths per tick at 20 Hz instead of stepping.
LOAD_TAU_S = 4.0
# A stalled loop (long dt) must not turn the filter into a step.
MAX_DT_S = 0.5
# Below this the filter snaps to the target instead of decaying forever,
# so an unhitched truck returns to the baseline exactly.
_SNAP = 1e-3

# Multipliers at full load (load factor 1). Each scales linearly with the
# load factor between 1.0 (neutral) and the value below.
# Follow farther back: time headway up to x1.5 (1.5 s -> 2.25 s).
HEADWAY_MAX_SCALE = 1.5
# Bigger bumper-to-bumper minimum: up to x1.6 (5 m -> 8 m).
MIN_GAP_MAX_SCALE = 1.6
# Lower lateral-acceleration limit through corners: down to x0.7, which
# caps corner speed at sqrt(0.7) = 0.84 of the unloaded value.
LAT_ACCEL_MIN_SCALE = 0.7
# Time-to-collision below which the follower hard-brakes: up to x1.4,
# so a loaded truck starts its emergency braking earlier.
TTC_MAX_SCALE = 1.4
# pedal = a_cmd / max_decel: a higher value is a softer pedal for the
# same commanded decel, a lower one makes the same request a firmer
# pedal. The AEB path already saturates the pedal, and a loaded truck
# gets its earlier, firmer braking from headway, TTC and corner speed,
# so the pedal scale is deliberately left alone.
MAX_DECEL_SCALE = 1.0

# Floors that hold even under load (the driving-style presets use them).
HEADWAY_FLOOR_S = 1.0
MIN_GAP_FLOOR_M = 3.0
# 0 disables the corner limit and stays 0; anything enabled never goes
# below this (m/s^2).
LAT_ACCEL_FLOOR_MPS2 = 1.0
# A baseline already below a raising floor is lifted to it once a trailer
# is hitched; the lift ramps in over this much load so it cannot step.
_FLOOR_RAMP = EMPTY_TRAILER_LOAD

# The only ControllerConfig fields this module reads or writes.
FIELDS = (
    "lead_time_headway_s",
    "lead_min_gap_m",
    "max_decel_mps2",
    "max_lat_accel_mps2",
    "lead_ttc_brake_s",
)


def load_factor(trailer_attached: bool | None, cargo_mass_kg: float | None) -> float:
    """Instantaneous load target 0..1; unreadable input is neutral (0)."""
    if not trailer_attached:
        return 0.0
    try:
        mass = float(cargo_mass_kg)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(mass) or mass < 0.0:
        return 0.0
    cargo = float(np.interp(mass, _MASS_KG, _LOAD))
    return EMPTY_TRAILER_LOAD + (1.0 - EMPTY_TRAILER_LOAD) * cargo


def load_multipliers(load: float) -> dict[str, float]:
    """Multipliers for the whitelisted fields at a load factor 0..1."""
    load = min(max(load, 0.0), 1.0) if math.isfinite(load) else 0.0
    return {
        "lead_time_headway_s": 1.0 + (HEADWAY_MAX_SCALE - 1.0) * load,
        "lead_min_gap_m": 1.0 + (MIN_GAP_MAX_SCALE - 1.0) * load,
        "max_decel_mps2": MAX_DECEL_SCALE,
        "max_lat_accel_mps2": 1.0 - (1.0 - LAT_ACCEL_MIN_SCALE) * load,
        "lead_ttc_brake_s": 1.0 + (TTC_MAX_SCALE - 1.0) * load,
    }


def baseline_of(cfg: ControllerConfig) -> dict[str, float]:
    """Snapshot of the whitelisted fields, to pass back as the baseline."""
    return {name: float(getattr(cfg, name)) for name in FIELDS}


def _raised(base: float, scale: float, floor: float, load: float) -> float:
    scaled = base * scale
    if base >= floor:
        return scaled
    # Odd baseline under the floor: lift toward it as the trailer appears.
    ramp = min(load / _FLOOR_RAMP, 1.0)
    return max(scaled, base + ramp * (floor - base))


def scaled_values(baseline: Mapping[str, float], load: float) -> dict[str, float]:
    """Whitelisted fields for `baseline` at `load`; absent or non-finite stay put."""
    load = min(max(load, 0.0), 1.0) if math.isfinite(load) else 0.0
    mult = load_multipliers(load)
    out: dict[str, float] = {}
    for name in FIELDS:
        base = baseline.get(name)
        if base is None:
            continue
        base = float(base)
        if load == 0.0 or not math.isfinite(base):
            out[name] = base
        elif name == "lead_time_headway_s":
            out[name] = _raised(base, mult[name], HEADWAY_FLOOR_S, load)
        elif name == "lead_min_gap_m":
            out[name] = _raised(base, mult[name], MIN_GAP_FLOOR_M, load)
        elif name == "max_lat_accel_mps2":
            # Never lowered below the floor, never raised: 0 stays off.
            out[name] = max(base * mult[name], min(base, LAT_ACCEL_FLOOR_MPS2))
        else:
            out[name] = base * mult[name]
    return out


class LoadScale:
    """Smoothed load factor plus idempotent apply/restore on a config."""

    def __init__(self) -> None:
        self.load = 0.0

    def reset(self) -> None:
        self.load = 0.0

    def update(self, trailer_attached: bool | None,
               cargo_mass_kg: float | None, dt: float) -> float:
        """Advance the low-pass one tick and return the smoothed load."""
        target = load_factor(trailer_attached, cargo_mass_kg)
        if not math.isfinite(dt) or dt <= 0.0:
            return self.load
        alpha = 1.0 - math.exp(-min(dt, MAX_DT_S) / LOAD_TAU_S)
        self.load += alpha * (target - self.load)
        if abs(target - self.load) < _SNAP:
            self.load = target
        return self.load

    @property
    def multipliers(self) -> dict[str, float]:
        return load_multipliers(self.load)

    def apply(self, cfg: ControllerConfig, baseline: Mapping[str, float]) -> None:
        """Write baseline x load multipliers; same result however often called."""
        for name, value in scaled_values(baseline, self.load).items():
            setattr(cfg, name, value)

    @staticmethod
    def restore(cfg: ControllerConfig, baseline: Mapping[str, float]) -> None:
        """Put the baseline values back exactly."""
        for name in FIELDS:
            if name in baseline:
                setattr(cfg, name, baseline[name])
