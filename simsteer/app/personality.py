"""Driving-style presets: Relaxed / Standard / Assertive.

A preset is a handful of multipliers on the player's own longitudinal
tuning, written into `ControllerConfig` at runtime the same way the tuner
sliders write them. It writes speed and pedal limits only, including the
corner speed cap `max_lat_accel_mps2` (a cap on cornering speed, not a
steering gain). It never touches a steering or lateral-control field and
never `max_speed_mps`. Standard is the player's baseline (the stock defaults until
`snapshot()` records their tuned values), so choosing Standard gives back
exactly what they had before.

Pedal semantics matter for the direction of two fields. The controller maps
commanded acceleration to a pedal fraction as `a / max_accel_mps2` and
`-a / max_decel_mps2`, so a HIGHER value means a SOFTER pedal for the same
commanded acceleration. Relaxed therefore raises `max_decel_mps2` and
`max_accel_mps2` (gentler pedals) while it also lengthens the headway and
min gap (it starts braking earlier); Assertive does the opposite.

A preset is "Custom" as soon as the config no longer matches it (the player
moved a tuner slider). `apply()` then leaves the config alone until a preset
is selected again.

The class holds no reference to a config; every method that reads or writes
one takes it as an argument, so the app layer decides where it lives.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

from simsteer.core.control import ControllerConfig

CUSTOM = "Custom"

# The only ControllerConfig fields a preset may write: following, pedal and
# corner-speed limits. No steering field.
WHITELIST: tuple[str, ...] = (
    "lead_time_headway_s",
    "lead_min_gap_m",
    "max_decel_mps2",
    "max_accel_mps2",
    "max_lat_accel_mps2",
    "lead_gap_p_gain",
)

# (floor, ceiling) per whitelisted field, applied to every preset value. The
# ceilings are the tuner slider maxima; the floors are safety limits above
# the slider minima (headway >= 1.0 s, gap >= 3 m, and a corner limit that
# can never be switched off by a preset, since 0 disables it).
LIMITS: dict[str, tuple[float, float]] = {
    "lead_time_headway_s": (1.0, 4.0),
    "lead_min_gap_m": (3.0, 15.0),
    "max_decel_mps2": (1.0, 9.0),
    "max_accel_mps2": (0.5, 5.0),
    "max_lat_accel_mps2": (1.0, 8.0),
    "lead_gap_p_gain": (0.05, 1.0),
}

_ROUND = 4
_TOL = 1e-6


@dataclass(frozen=True)
class Preset:
    """Multipliers on the baseline value of each whitelisted field."""

    name: str
    bars: int
    lead_time_headway_s: float = 1.0
    lead_min_gap_m: float = 1.0
    max_decel_mps2: float = 1.0
    max_accel_mps2: float = 1.0
    max_lat_accel_mps2: float = 1.0
    lead_gap_p_gain: float = 1.0

    @property
    def is_identity(self) -> bool:
        return all(getattr(self, f) == 1.0 for f in WHITELIST)


PRESETS: tuple[Preset, ...] = (
    Preset("Relaxed", bars=1,
           lead_time_headway_s=1.45, lead_min_gap_m=1.4,
           max_decel_mps2=1.25, max_accel_mps2=1.2,
           max_lat_accel_mps2=0.78, lead_gap_p_gain=0.7),
    Preset("Standard", bars=2),
    Preset("Assertive", bars=3,
           lead_time_headway_s=0.8, lead_min_gap_m=0.7,
           max_decel_mps2=0.85, max_accel_mps2=0.8,
           max_lat_accel_mps2=1.2, lead_gap_p_gain=1.3),
)

DEFAULT = "Standard"


def clamp(field: str, value: float) -> float:
    lo, hi = LIMITS[field]
    return min(max(float(value), lo), hi)


def _defaults() -> dict[str, float]:
    cfg = ControllerConfig()
    return {f: float(getattr(cfg, f)) for f in WHITELIST}


class Personality:
    """Selected driving style, applied onto a `ControllerConfig`."""

    def __init__(self, name: str = DEFAULT,
                 presets: tuple[Preset, ...] = PRESETS) -> None:
        self._presets = {p.name: p for p in presets}
        self._order = tuple(p.name for p in presets)
        if CUSTOM in self._presets:
            raise ValueError(f"{CUSTOM!r} is reserved")
        self._baseline: dict[str, float] | None = None
        self._selected = self._check(name)
        self._pending = True   # first apply() writes the selection

    # ----- selection -----

    @property
    def names(self) -> tuple[str, ...]:
        return self._order

    @property
    def selected(self) -> str:
        """Last selected preset (never Custom)."""
        return self._selected

    def _check(self, name: str) -> str:
        if name not in self._presets:
            raise ValueError(f"unknown driving style {name!r}; "
                             f"expected one of {', '.join(self._order)}")
        return name

    def select(self, name: str) -> str:
        """Choose a preset; the next `apply()` writes it. Raises on unknown names."""
        self._selected = self._check(name)
        self._pending = True
        return self._selected

    def cycle(self) -> str:
        """Next preset in order, wrapping Relaxed -> Standard -> Assertive -> Relaxed.

        From Custom this moves on from the last selected preset.
        """
        i = self._order.index(self._selected)
        return self.select(self._order[(i + 1) % len(self._order)])

    # ----- baseline -----

    def snapshot(self, cfg: ControllerConfig) -> dict[str, float]:
        """Record the config's whitelisted values as the Standard baseline."""
        self._baseline = {f: float(getattr(cfg, f)) for f in WHITELIST}
        return dict(self._baseline)

    @property
    def baseline(self) -> dict[str, float]:
        """Standard values: the last snapshot, else the stock defaults."""
        return dict(self._baseline if self._baseline is not None else _defaults())

    def restore(self, cfg: ControllerConfig) -> dict[str, float]:
        """Write the recorded baseline back as-is (no clamping) and pick Standard."""
        base = self.baseline
        for f, v in base.items():
            setattr(cfg, f, v)
        self._selected = DEFAULT if DEFAULT in self._presets else self._order[0]
        self._pending = False
        return base

    # ----- values -----

    def values(self, name: str) -> dict[str, float]:
        """Whitelisted values of a preset, clamped to `LIMITS`.

        A preset that changes nothing (Standard) returns the baseline as-is,
        so it is exactly what the player had even if it lies outside `LIMITS`.
        """
        preset = self._presets[self._check(name)]
        base = self.baseline
        if preset.is_identity:
            return base
        return {f: round(clamp(f, base[f] * getattr(preset, f)), _ROUND)
                for f in WHITELIST}

    def matches(self, cfg: ControllerConfig, name: str) -> bool:
        want = self.values(name)
        return all(math.isclose(float(getattr(cfg, f)), want[f],
                                rel_tol=_TOL, abs_tol=_TOL) for f in WHITELIST)

    def current(self, cfg: ControllerConfig) -> str:
        """Selected preset name, or "Custom" once the config has drifted from it."""
        return self._selected if self.matches(cfg, self._selected) else CUSTOM

    # ----- applying -----

    def apply(self, cfg: ControllerConfig) -> bool:
        """Write the selected preset's whitelisted fields; True if it wrote.

        A freshly selected preset is written once. If the player has since
        moved a slider (state is Custom) this does nothing until `select()`
        or `cycle()` picks a preset again. The first call records the
        config as the baseline if `snapshot()` was never called.
        """
        if not self._pending:
            return False
        if self._baseline is None:
            self.snapshot(cfg)
        self._pending = False
        values = self.values(self._selected)
        changed = False
        for f, v in values.items():
            if getattr(cfg, f) != v:
                setattr(cfg, f, v)
                changed = True
        return changed

    # ----- HUD -----

    def hud_label(self, cfg: ControllerConfig) -> str:
        return self.current(cfg)

    def bars(self, cfg: ControllerConfig) -> int:
        """1..3; Custom keeps the bars of the last selected preset."""
        del cfg
        return self._presets[self._selected].bars

    # ----- persistence -----

    def state(self) -> dict[str, str]:
        """Plain dict for the settings file: the selected name only."""
        return {"name": self._selected}

    @classmethod
    def from_state(cls, state: object,
                   presets: tuple[Preset, ...] = PRESETS) -> Personality:
        """Rebuild from `state()`; anything unreadable falls back to Standard."""
        name = state.get("name") if isinstance(state, dict) else None
        if not isinstance(name, str):
            name = None
        known = {p.name for p in presets}
        return cls(name if name in known else DEFAULT, presets)


def _check_fields() -> None:
    fields = {f.name for f in dataclasses.fields(ControllerConfig)}
    missing = [f for f in WHITELIST if f not in fields]
    if missing:
        raise RuntimeError(f"personality whitelist names unknown fields: {missing}")


_check_fields()
