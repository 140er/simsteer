"""Driving-style presets only touch whitelisted longitudinal fields."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from simsteer.app import personality as pers
from simsteer.app.personality import CUSTOM, LIMITS, PRESETS, WHITELIST, Personality
from simsteer.core.constants import IDX_N, PLAN_WIDTH
from simsteer.core.control import ControllerConfig, LongitudinalController
from simsteer.core.postprocess import Decoded

LATERAL_PREFIXES = ("steer_", "understeer_", "curvature_", "wheel_trim")
LATERAL_FIELDS = {"lookahead_s", "wheelbase_m", "axis_bias", "axis_deadband",
                  "max_speed_mps", "lat_jerk_max_mps3", "auto_anticipation"}


def _values(cfg: ControllerConfig) -> dict:
    return dataclasses.asdict(cfg)


# ----- table / whitelist -----

def test_standard_equals_controller_defaults():
    p = Personality("Standard")
    cfg = ControllerConfig()
    before = _values(cfg)
    assert p.values("Standard") == {f: before[f] for f in WHITELIST}
    assert p.matches(cfg, "Standard")
    p.apply(cfg)
    assert _values(cfg) == before


@pytest.mark.parametrize("name", [p.name for p in PRESETS])
def test_preset_only_writes_whitelisted_fields(name):
    cfg = ControllerConfig()
    cfg.max_speed_mps = 31.0
    before = _values(cfg)
    p = Personality(name)
    p.apply(cfg)
    after = _values(cfg)
    changed = {k for k in before if before[k] != after[k]}
    assert changed <= set(WHITELIST)
    for k in set(before) - set(WHITELIST):
        assert after[k] == before[k], k
    assert after["max_speed_mps"] == 31.0


def test_whitelist_has_no_lateral_field():
    names = {f.name for f in dataclasses.fields(ControllerConfig)}
    assert set(WHITELIST) <= names
    for f in WHITELIST:
        assert not f.startswith(LATERAL_PREFIXES)
        assert f not in LATERAL_FIELDS
    assert set(LIMITS) == set(WHITELIST)


def test_preset_ordering_matches_intent():
    p = Personality()
    r, s, a = (p.values(n) for n in ("Relaxed", "Standard", "Assertive"))
    assert r["lead_time_headway_s"] > s["lead_time_headway_s"] > a["lead_time_headway_s"]
    assert r["lead_min_gap_m"] > s["lead_min_gap_m"] > a["lead_min_gap_m"]
    assert r["max_lat_accel_mps2"] < s["max_lat_accel_mps2"] < a["max_lat_accel_mps2"]
    # Higher value = softer pedal per commanded m/s^2.
    assert r["max_decel_mps2"] > s["max_decel_mps2"] > a["max_decel_mps2"]
    assert r["max_accel_mps2"] > s["max_accel_mps2"] > a["max_accel_mps2"]


def test_values_stay_inside_limits():
    p = Personality()
    for name in p.names:
        for f, v in p.values(name).items():
            lo, hi = LIMITS[f]
            assert lo <= v <= hi, (name, f, v)


def test_floors_hold_even_if_a_preset_is_edited():
    wild = dataclasses.replace(
        PRESETS[2], lead_time_headway_s=0.1, lead_min_gap_m=0.1,
        max_decel_mps2=0.01, max_accel_mps2=99.0, max_lat_accel_mps2=0.0,
        lead_gap_p_gain=50.0)
    p = Personality("Assertive", presets=(PRESETS[0], PRESETS[1], wild))
    cfg = ControllerConfig()
    p.apply(cfg)
    assert cfg.lead_time_headway_s == 1.0
    assert cfg.lead_min_gap_m == 3.0
    assert cfg.max_lat_accel_mps2 > 0.0
    for f in WHITELIST:
        lo, hi = LIMITS[f]
        assert lo <= getattr(cfg, f) <= hi


def test_floors_hold_for_a_low_player_baseline():
    cfg = ControllerConfig()
    cfg.lead_time_headway_s = 1.1
    cfg.lead_min_gap_m = 3.2
    p = Personality("Assertive")
    p.snapshot(cfg)
    p.apply(cfg)
    assert cfg.lead_time_headway_s >= 1.0
    assert cfg.lead_min_gap_m >= 3.0


# ----- selection -----

def test_cycle_order_wraps():
    p = Personality("Relaxed")
    assert [p.cycle() for _ in range(4)] == ["Standard", "Assertive", "Relaxed", "Standard"]


def test_unknown_name_rejected():
    p = Personality()
    with pytest.raises(ValueError):
        p.select("Aggressive")
    with pytest.raises(ValueError):
        p.select(CUSTOM)
    with pytest.raises(ValueError):
        Personality("nope")
    assert p.selected == "Standard"


def test_custom_is_a_reserved_preset_name():
    with pytest.raises(ValueError):
        Personality(presets=(pers.Preset(CUSTOM, bars=1),))


# ----- Custom state -----

def test_custom_detected_after_a_field_changes():
    cfg = ControllerConfig()
    p = Personality("Relaxed")
    p.apply(cfg)
    assert p.current(cfg) == "Relaxed"
    assert p.hud_label(cfg) == "Relaxed"
    cfg.lead_time_headway_s += 0.05            # tuner slider moved
    assert p.current(cfg) == CUSTOM
    assert p.hud_label(cfg) == CUSTOM
    assert p.bars(cfg) == 1                    # last selected preset's bars


def test_apply_does_not_overwrite_custom_until_reselected():
    cfg = ControllerConfig()
    p = Personality("Relaxed")
    p.apply(cfg)
    cfg.max_decel_mps2 = 7.7
    assert p.apply(cfg) is False
    assert cfg.max_decel_mps2 == 7.7
    p.select("Relaxed")
    assert p.apply(cfg) is True
    assert p.current(cfg) == "Relaxed"
    assert cfg.max_decel_mps2 == p.values("Relaxed")["max_decel_mps2"]


def test_apply_is_idempotent_and_reports_writes():
    cfg = ControllerConfig()
    p = Personality("Assertive")
    assert p.apply(cfg) is True
    assert p.apply(cfg) is False
    assert Personality("Standard").apply(ControllerConfig()) is False


def test_cycling_after_custom_applies_the_next_preset():
    cfg = ControllerConfig()
    p = Personality("Standard")
    p.apply(cfg)
    cfg.lead_min_gap_m = 9.0
    assert p.current(cfg) == CUSTOM
    assert p.cycle() == "Assertive"
    p.apply(cfg)
    assert p.current(cfg) == "Assertive"


def test_hud_labels_and_bars():
    cfg = ControllerConfig()
    p = Personality("Relaxed")
    seen = []
    for _ in range(3):
        p.apply(cfg)
        seen.append((p.hud_label(cfg), p.bars(cfg)))
        p.cycle()
    assert seen == [("Relaxed", 1), ("Standard", 2), ("Assertive", 3)]


# ----- snapshot / restore -----

def test_snapshot_restore_round_trip():
    cfg = ControllerConfig()
    cfg.lead_time_headway_s = 1.8              # the player's tuned value
    cfg.max_decel_mps2 = 5.5
    before = _values(cfg)
    p = Personality("Relaxed")
    p.snapshot(cfg)
    p.apply(cfg)
    assert _values(cfg) != before
    assert p.restore(cfg) == {f: before[f] for f in WHITELIST}
    assert _values(cfg) == before
    assert p.selected == "Standard" and p.current(cfg) == "Standard"
    assert p.apply(cfg) is False               # restore is not re-overwritten


def test_standard_is_the_snapshotted_baseline():
    cfg = ControllerConfig()
    cfg.lead_time_headway_s = 2.0
    p = Personality("Standard")
    p.snapshot(cfg)
    assert p.apply(cfg) is False
    assert cfg.lead_time_headway_s == 2.0
    p.select("Relaxed")
    p.apply(cfg)
    assert cfg.lead_time_headway_s > 2.0
    p.select("Standard")
    p.apply(cfg)
    assert cfg.lead_time_headway_s == 2.0


def test_first_apply_records_the_baseline_if_none_was_taken():
    cfg = ControllerConfig()
    cfg.lead_time_headway_s = 2.0
    p = Personality("Standard")
    p.apply(cfg)                               # must not overwrite with defaults
    assert cfg.lead_time_headway_s == 2.0
    assert p.baseline["lead_time_headway_s"] == 2.0


def test_standard_is_exact_even_below_the_floors():
    cfg = ControllerConfig()
    cfg.lead_min_gap_m = 1.5                   # below the preset floor
    cfg.lead_time_headway_s = 0.80001
    before = _values(cfg)
    p = Personality("Relaxed")
    p.snapshot(cfg)
    p.apply(cfg)
    p.restore(cfg)
    assert _values(cfg) == before
    assert p.current(cfg) == "Standard"
    p.select("Assertive")
    p.apply(cfg)
    assert cfg.lead_min_gap_m >= 3.0           # other presets stay floored
    p.select("Standard")
    assert p.apply(cfg) is True
    assert _values(cfg) == before
    assert p.current(cfg) == "Standard"


def test_snapshot_returns_a_copy():
    cfg = ControllerConfig()
    p = Personality()
    snap = p.snapshot(cfg)
    snap["lead_time_headway_s"] = 99.0
    assert p.baseline["lead_time_headway_s"] == cfg.lead_time_headway_s


# ----- persistence -----

def test_state_dict_round_trip():
    p = Personality("Assertive")
    state = p.state()
    assert state == {"name": "Assertive"}
    assert Personality.from_state(state).selected == "Assertive"
    assert Personality.from_state(dict(state)).state() == state


@pytest.mark.parametrize("bad", [None, {}, {"name": "Aggressive"}, {"name": CUSTOM},
                                 {"name": 3}, {"name": []}, {"name": {}}, "Relaxed", []])
def test_bad_state_falls_back_to_standard(bad):
    assert Personality.from_state(bad).selected == "Standard"


# ----- measured behaviour on the real LongitudinalController -----

V_LEAD = 20.0
V_SET = 25.0
DT = 0.05
PLANT_ACCEL = 2.0     # m/s^2 at full throttle
PLANT_DECEL = 6.0     # m/s^2 at full brake
STYLES = ("Relaxed", "Standard", "Assertive")


def _decoded(lead_x: float, lead_v: float, v_plan: float = V_SET) -> Decoded:
    plan = np.zeros((IDX_N, PLAN_WIDTH), dtype=np.float32)
    plan[:, 3] = v_plan
    lead_prob = np.zeros(3)
    lead_prob[0] = 0.95
    leads = np.zeros((3, 6, 4))
    leads[0, :, 0] = lead_x
    leads[0, :, 2] = lead_v
    return Decoded(
        plan=plan, plan_std=np.zeros_like(plan),
        lane_lines=np.zeros((4, IDX_N, 2)), lane_lines_prob=np.zeros(4),
        road_edges=np.zeros((2, IDX_N, 2)),
        pose=np.zeros(6), pose_std=np.zeros(6),
        road_transform=np.zeros(6), road_transform_std=np.zeros(6),
        wide_from_device_euler=np.zeros(3),
        desire_state=np.zeros(8), lead_prob=lead_prob,
        leads=leads, leads_std=np.zeros((3, 6, 4)))


def _drive(name: str, gap: float, v: float, lead_v: float, seconds: float) -> dict:
    """Close the loop: the real controller behind a lead at constant speed."""
    cfg = ControllerConfig()
    cfg.max_speed_mps = 30.0
    Personality(name).apply(cfg)
    lc = LongitudinalController(cfg)
    peak_decel, min_gap, onset_gap = 0.0, gap, None
    for _ in range(int(seconds / DT)):
        throttle, brake = lc.compute(_decoded(gap, lead_v), v)
        if brake > 0.0 and onset_gap is None:
            onset_gap = gap
        peak_decel = max(peak_decel, brake * PLANT_DECEL)
        v = max(0.0, v + (throttle * PLANT_ACCEL - brake * PLANT_DECEL) * DT)
        gap += (lead_v - v) * DT
        min_gap = min(min_gap, gap)
    return {"gap": gap, "v": v, "peak_decel": peak_decel,
            "min_gap": min_gap, "onset_gap": onset_gap}


def test_following_distance_and_braking_follow_the_presets():
    # Lead at constant speed: every style settles at its own headway gap.
    steady = {n: _drive(n, gap=40.0, v=V_LEAD, lead_v=V_LEAD, seconds=120.0) for n in STYLES}
    # Cruising at 25 m/s toward a lead doing 15 m/s, far ahead.
    closing = {n: _drive(n, gap=200.0, v=V_SET, lead_v=15.0, seconds=60.0) for n in STYLES}
    for n, r in steady.items():
        want = Personality(n).values(n)
        assert r["v"] == pytest.approx(V_LEAD, abs=0.3)
        # The controller's 0.1 m/s^2 deadband leaves a little residual error.
        assert r["gap"] == pytest.approx(
            want["lead_time_headway_s"] * V_LEAD + want["lead_min_gap_m"], abs=2.5)
    assert steady["Relaxed"]["gap"] > steady["Standard"]["gap"] > steady["Assertive"]["gap"]

    # Relaxed starts braking earlier and peaks softer; Assertive the reverse.
    assert (closing["Relaxed"]["onset_gap"] > closing["Standard"]["onset_gap"]
            > closing["Assertive"]["onset_gap"])
    assert (closing["Relaxed"]["peak_decel"] < closing["Standard"]["peak_decel"]
            < closing["Assertive"]["peak_decel"])
    assert (closing["Relaxed"]["min_gap"] > closing["Standard"]["min_gap"]
            > closing["Assertive"]["min_gap"] > 0.0)
