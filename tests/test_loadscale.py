"""Load-aware longitudinal tuning: table, smoothing, whitelist, and behaviour."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from simsteer.app import loadscale as ls
from simsteer.app.loadscale import LoadScale, baseline_of, load_factor, load_multipliers
from simsteer.core.constants import IDX_N, T_IDXS
from simsteer.core.control import ControllerConfig, LongitudinalController
from test_corner_anticipation import _decoded

DT = 0.05  # the 20 Hz loop
T = np.asarray(T_IDXS, dtype=np.float32)
FULL_KG = 38000.0


def _changed(a: ControllerConfig, b: ControllerConfig) -> set[str]:
    da, db = dataclasses.asdict(a), dataclasses.asdict(b)
    return {k for k in da if da[k] != db[k]}


def _settled(trailer: bool, mass: float, seconds: float = 60.0) -> LoadScale:
    scale = LoadScale()
    for _ in range(int(seconds / DT)):
        scale.update(trailer, mass, DT)
    return scale


# --- multiplier table ---

def test_multipliers_monotonic_in_mass():
    masses = np.linspace(0, 45000, 91)
    rows = [load_multipliers(load_factor(True, m)) for m in masses]
    for name in ("lead_time_headway_s", "lead_min_gap_m", "lead_ttc_brake_s"):
        vals = [r[name] for r in rows]
        assert vals == sorted(vals) and vals[-1] > vals[0] >= 1.0
    lat = [r["max_lat_accel_mps2"] for r in rows]
    assert lat == sorted(lat, reverse=True) and lat[-1] < lat[0] <= 1.0


def test_multipliers_stay_inside_documented_bounds():
    full = load_multipliers(load_factor(True, 1e9))
    assert full["lead_time_headway_s"] == pytest.approx(1.5)
    assert full["lead_min_gap_m"] == pytest.approx(1.6)
    assert full["max_lat_accel_mps2"] == pytest.approx(0.7)
    assert full["lead_ttc_brake_s"] == pytest.approx(1.4)
    assert load_multipliers(5.0) == full and load_multipliers(-1.0) == load_multipliers(0.0)


def test_empty_trailer_is_a_small_effect_and_cargo_adds_on_top():
    empty = load_factor(True, 0.0)
    assert 0.0 < empty <= 0.15
    assert load_factor(True, 10000.0) > empty
    assert load_factor(True, 30000.0) == load_factor(True, 60000.0) == 1.0


@pytest.mark.parametrize("trailer,mass", [
    (None, None), (False, 38000.0), (None, 38000.0),
    (True, None), (True, math.nan), (True, math.inf), (True, -5.0), (True, "heavy"),
])
def test_unreadable_or_unhitched_is_neutral(trailer, mass):
    assert load_factor(trailer, mass) == 0.0
    assert load_multipliers(load_factor(trailer, mass)) == load_multipliers(0.0)


def test_non_finite_load_is_neutral():
    assert load_multipliers(math.nan) == load_multipliers(0.0)
    cfg = ControllerConfig()
    base = baseline_of(cfg)
    assert ls.scaled_values(base, math.nan) == base


# --- low-pass ---

def test_step_reaches_63_percent_after_one_time_constant():
    scale = LoadScale()
    target = load_factor(True, FULL_KG)
    for _ in range(round(ls.LOAD_TAU_S / DT)):
        scale.update(True, FULL_KG, DT)
    assert scale.load / target == pytest.approx(1 - math.exp(-1), abs=0.01)


def test_config_never_steps_more_than_a_bound_per_tick():
    cfg = ControllerConfig()
    base = baseline_of(cfg)
    scale = LoadScale()
    prev = dict(base)
    worst = {name: 0.0 for name in ls.FIELDS}
    for i in range(int(40 / DT)):
        hitched = i < int(20 / DT)  # hitch, then unhitch at 20 s
        scale.update(hitched, FULL_KG, DT)
        scale.apply(cfg, base)
        cur = baseline_of(cfg)
        for name in ls.FIELDS:
            worst[name] = max(worst[name], abs(cur[name] - prev[name]))
        prev = cur
    # alpha ~ 0.05 per tick of the whole span: headway 0.75 s, gap 3 m,
    # corner 1.35 m/s^2, ttc 0.8 s.
    assert worst["lead_time_headway_s"] < 0.05 * 0.75 * 1.05
    assert worst["lead_min_gap_m"] < 0.05 * 3.0 * 1.05
    assert worst["max_lat_accel_mps2"] < 0.05 * 1.35 * 1.05
    assert worst["lead_ttc_brake_s"] < 0.05 * 0.8 * 1.05
    assert worst["max_decel_mps2"] == 0.0


def test_bad_or_long_dt_does_not_step_or_corrupt():
    scale = LoadScale()
    for dt in (0.0, -1.0, math.nan, math.inf):
        assert scale.update(True, FULL_KG, dt) == 0.0
    scale.update(True, FULL_KG, 30.0)  # a stalled loop is capped, not a jump
    assert scale.load < 0.15


def test_unhitch_returns_to_baseline_exactly():
    cfg = ControllerConfig()
    base = baseline_of(cfg)
    scale = _settled(True, FULL_KG)
    scale.apply(cfg, base)
    assert baseline_of(cfg) != base
    for _ in range(int(60 / DT)):
        scale.update(False, FULL_KG, DT)
    scale.apply(cfg, base)
    assert baseline_of(cfg) == base


def test_unreadable_mass_mid_drive_fades_back_to_baseline():
    scale = _settled(True, FULL_KG)
    for _ in range(int(60 / DT)):
        scale.update(True, None, DT)
    assert scale.load == 0.0


# --- apply / restore / whitelist ---

def test_apply_is_idempotent_and_never_compounds():
    cfg = ControllerConfig()
    base = baseline_of(cfg)
    scale = _settled(True, FULL_KG)
    scale.apply(cfg, base)
    once = baseline_of(cfg)
    for _ in range(5):
        scale.apply(cfg, base)
    assert baseline_of(cfg) == once


def test_restore_is_exact():
    cfg = ControllerConfig()
    base = baseline_of(cfg)
    _settled(True, FULL_KG).apply(cfg, base)
    LoadScale.restore(cfg, base)
    assert cfg == ControllerConfig()


def test_applies_on_top_of_whatever_baseline_the_caller_passes():
    cfg = ControllerConfig()
    preset = {**baseline_of(cfg), "lead_time_headway_s": 2.0, "lead_min_gap_m": 7.0,
              "max_lat_accel_mps2": 3.0, "lead_ttc_brake_s": 2.5}
    scale = _settled(True, FULL_KG)
    scale.apply(cfg, preset)
    assert cfg.lead_time_headway_s == pytest.approx(3.0)
    assert cfg.lead_min_gap_m == pytest.approx(7.0 * 1.6)
    assert cfg.max_lat_accel_mps2 == pytest.approx(3.0 * 0.7)
    assert cfg.lead_ttc_brake_s == pytest.approx(2.5 * 1.4)
    # A later preset switch: the new baseline replaces, never stacks.
    calm = {**preset, "lead_time_headway_s": 1.5}
    scale.apply(cfg, calm)
    assert cfg.lead_time_headway_s == pytest.approx(2.25)


@pytest.mark.parametrize("mass", [0.0, 12000.0, FULL_KG])
def test_only_whitelisted_fields_differ(mass):
    cfg = ControllerConfig()
    cfg.max_speed_mps = 31.0
    cfg.steer_authority = 1.2
    before = ControllerConfig()
    before.max_speed_mps = 31.0
    before.steer_authority = 1.2
    _settled(True, mass).apply(cfg, baseline_of(cfg))
    diff = _changed(cfg, before)
    assert diff <= set(ls.FIELDS)
    assert "max_speed_mps" not in diff and "max_decel_mps2" not in diff
    for forbidden in ("steer_max", "lookahead_s", "wheelbase_m", "axis_bias",
                      "steer_authority", "curvature_anticipation_s",
                      "understeer_cap", "lat_jerk_max_mps3"):
        assert getattr(cfg, forbidden) == getattr(before, forbidden)


def test_whitelist_excludes_lateral_and_speed_cap():
    assert set(ls.FIELDS) == {"lead_time_headway_s", "lead_min_gap_m", "max_decel_mps2",
                              "max_lat_accel_mps2", "lead_ttc_brake_s"}
    for name in ls.FIELDS:
        assert name in {f.name for f in dataclasses.fields(ControllerConfig)}


def test_max_decel_pedal_scale_is_deliberately_unchanged():
    assert load_multipliers(1.0)["max_decel_mps2"] == 1.0


def test_extra_baseline_keys_and_missing_keys_are_ignored():
    cfg = ControllerConfig()
    scale = _settled(True, FULL_KG)
    scale.apply(cfg, {"lead_time_headway_s": 2.0, "steer_max": 0.1, "max_speed_mps": 1.0})
    assert cfg.lead_time_headway_s == pytest.approx(3.0)
    assert cfg.steer_max == 1.0 and cfg.max_speed_mps == ControllerConfig().max_speed_mps
    assert cfg.lead_min_gap_m == ControllerConfig().lead_min_gap_m


# --- floors ---

def test_floors_hold_on_odd_baselines():
    cfg = ControllerConfig()
    scale = _settled(True, FULL_KG)
    scale.apply(cfg, {"lead_time_headway_s": 0.4, "lead_min_gap_m": 1.0,
                      "max_lat_accel_mps2": 1.2})
    assert cfg.lead_time_headway_s >= 1.0 and cfg.lead_min_gap_m >= 3.0
    assert cfg.max_lat_accel_mps2 == pytest.approx(1.0)  # 1.2 x 0.7 clamps at the floor


def test_lat_accel_disabled_stays_disabled_and_low_baseline_is_not_raised():
    cfg = ControllerConfig()
    scale = _settled(True, FULL_KG)
    scale.apply(cfg, {"max_lat_accel_mps2": 0.0})
    assert cfg.max_lat_accel_mps2 == 0.0
    scale.apply(cfg, {"max_lat_accel_mps2": 0.6})
    assert cfg.max_lat_accel_mps2 == 0.6


def test_odd_baseline_lifts_to_floor_without_a_step():
    cfg = ControllerConfig()
    base = {"lead_time_headway_s": 0.4, "lead_min_gap_m": 1.0}
    scale = LoadScale()
    prev = 0.4
    for _ in range(int(30 / DT)):
        scale.update(True, FULL_KG, DT)
        scale.apply(cfg, base)
        assert abs(cfg.lead_time_headway_s - prev) < 0.1
        prev = cfg.lead_time_headway_s
    scale.reset()
    scale.apply(cfg, base)
    assert cfg.lead_time_headway_s == 0.4


# --- behaviour through the real controller ---

def _lead_scenario(mass: float | None) -> tuple[float, float, float]:
    """Close on a 15 m/s lead from 200 m at 25 m/s.

    Returns (gap at first brake, steady gap, closest gap).
    """
    cfg = ControllerConfig()
    base = baseline_of(cfg)
    if mass is not None:
        scale = _settled(True, mass)
        scale.apply(cfg, base)
    lc = LongitudinalController(cfg)
    dec = _decoded(np.zeros(IDX_N))
    dec.lead_prob[0] = 1.0
    gap, v, v_lead = 200.0, 25.0, 15.0
    onset, closest = None, gap
    for _ in range(int(120 / DT)):
        dec.leads[0, 0, :] = [gap, 0.0, v_lead, 0.0]
        throttle, brake = lc.compute(dec, v)
        if brake > 0.0 and onset is None:
            onset = gap
        v = max(0.0, v + (throttle * cfg.max_accel_mps2 - brake * cfg.max_decel_mps2) * DT)
        gap += (v_lead - v) * DT
        closest = min(closest, gap)
    assert onset is not None
    return onset, gap, closest


def test_loaded_truck_brakes_earlier_and_follows_farther():
    empty_onset, empty_gap, empty_min = _lead_scenario(None)
    load_onset, load_gap, load_min = _lead_scenario(FULL_KG)
    assert load_onset > empty_onset + 10.0
    assert load_gap > empty_gap + 8.0
    assert load_min > empty_min
    # Steady gap is the headway law: TR * v_lead + min_gap.
    assert empty_gap == pytest.approx(1.5 * 15.0 + 5.0, abs=2.0)
    assert load_gap == pytest.approx(2.25 * 15.0 + 8.0, abs=2.0)


def _corner(mass: float | None) -> tuple[float, float]:
    cfg = ControllerConfig()
    cfg.max_speed_mps = 30.0
    if mass is not None:
        _settled(True, mass).apply(cfg, baseline_of(cfg))
    lc = LongitudinalController(cfg)
    _, brake = lc.compute(_decoded(np.where(T > 1.5, 0.2, 0.0)), 25.0)
    return lc.last_v_safe_corner, brake


def test_loaded_truck_takes_corners_slower():
    v_empty, brake_empty = _corner(None)
    v_loaded, brake_loaded = _corner(FULL_KG)
    assert v_loaded < v_empty
    assert v_loaded / v_empty == pytest.approx(math.sqrt(0.7), rel=1e-3)
    assert brake_loaded > brake_empty > 0.0
