from __future__ import annotations

import random

import pytest

from simsteer.app import alerts, audio
from simsteer.app.alerts import AlertInputs, AlertManager, Level

DT = 0.05
GOOD = (0.9, 0.9, 0.9, 0.9)


def drive(mgr, seconds, t0=0.0, **kw):
    """Tick the manager at 20 Hz with fixed inputs; return (t_end, outputs)."""
    kw.setdefault("engaged", True)
    kw.setdefault("speed", 20.0)
    kw.setdefault("lane_line_probs", GOOD)
    outs = []
    n = int(round(seconds / DT))
    for i in range(n):
        outs.append((t0 + i * DT, mgr.update(t0 + i * DT, AlertInputs(**kw))))
    return t0 + n * DT, outs


def sounds(outs):
    return [(t, o.sound.key) for t, o in outs if o.sound is not None]


def test_clean_timeline_has_no_alerts():
    rng = random.Random(7)
    mgr = AlertManager(codriver=True)
    t = 0.0
    for i in range(60 * 20):
        t = i * DT
        out = mgr.update(t, AlertInputs(
            engaged=True, speed=22.0 + rng.uniform(-1, 1),
            lane_line_probs=tuple(0.9 + rng.uniform(-0.05, 0.05)
                                  for _ in range(4)),
            plan_std=0.3 + rng.uniform(0, 0.1),
            lead_prob=0.9, lead_ttc=8.0 + rng.uniform(-1, 1),
            fps=20.0 + rng.uniform(-1, 1),
            speed_limit_mps=22.2, fuel_range_m=500_000.0,
            rest_stop_s=7200.0, damage=0.0))
        assert out.alert is None and out.sound is None and not out.active


def test_aeb_is_immediate_once():
    mgr = AlertManager()
    t, outs = drive(mgr, 1.0)
    _, outs = drive(mgr, 3.0, t0=t, aeb=True)
    assert outs[0][1].alert.level is Level.IMMEDIATE
    assert outs[0][1].alert.text.startswith("TAKE OVER")
    assert [k for _, k in sounds(outs)] == ["aeb"]
    assert all(o.alert.level is Level.IMMEDIATE for _, o in outs)


def test_aeb_ignored_when_not_engaged():
    _, outs = drive(AlertManager(), 2.0, engaged=False, aeb=True)
    assert all(o.alert is None for _, o in outs)


def test_aeb_flicker_does_not_repeat_sound_inside_cooldown():
    mgr = AlertManager()
    t = 0.0
    found = []
    for i in range(10):
        t, outs = drive(mgr, 0.2, t0=t, aeb=(i % 2 == 0))
        found += sounds(outs)
    assert len(found) == 1


def test_telemetry_loss_warns_then_takes_over():
    mgr = AlertManager()
    t0, _ = drive(mgr, 1.0)
    t, outs = drive(mgr, 2.0, t0=t0, telemetry_ok=False)
    first = {}
    for tt, o in outs:
        if o.alert is not None:
            first.setdefault(o.alert.level, tt - t0)
    assert first[Level.WARNING] == pytest.approx(0.3, abs=DT)
    assert first[Level.IMMEDIATE] == pytest.approx(1.0, abs=DT)
    assert [k for _, k in sounds(outs)] == ["telemetry_warn", "telemetry_lost"]
    _, outs = drive(mgr, 4.0, t0=t, telemetry_ok=True)
    assert outs[-1][1].alert is None


def test_fault_while_engaged_takes_over():
    _, outs = drive(AlertManager(), 1.0, fault=True)
    assert outs[-1][1].alert.key == "fault"
    assert outs[-1][1].alert.level is Level.IMMEDIATE


def test_priority_immediate_over_warning_over_info():
    mgr = AlertManager()
    _, outs = drive(mgr, 2.0, manual_override=True,
                    lane_line_probs=(0.2,) * 4)
    assert outs[-1][1].alert.level is Level.WARNING
    assert {a.level for a in outs[-1][1].active} == {Level.WARNING, Level.INFO}
    _, outs = drive(mgr, 1.0, t0=2.0, manual_override=True, aeb=True,
                    lane_line_probs=(0.2,) * 4)
    assert outs[-1][1].alert.level is Level.IMMEDIATE
    assert [a.level for a in outs[-1][1].active] == sorted(
        (a.level for a in outs[-1][1].active), reverse=True)


def test_lower_level_edge_under_higher_alert_is_silent():
    mgr = AlertManager()
    t, outs = drive(mgr, 1.0, aeb=True)
    t, outs = drive(mgr, 2.0, t0=t, aeb=True, manual_override=True)
    assert sounds(outs) == []


def test_lane_weak_hysteresis_and_debounce():
    mgr = AlertManager()
    t, _ = drive(mgr, 1.0)
    # A one-frame dip is below the debounce: nothing.
    t, outs = drive(mgr, DT, t0=t, lane_line_probs=(0.2,) * 4)
    t, outs2 = drive(mgr, 1.0, t0=t)
    assert all(o.alert is None for _, o in outs + outs2)
    # Between enter and exit: stays off while clear...
    t, outs = drive(mgr, 2.0, t0=t, lane_line_probs=(0.6,) * 4)
    assert all(o.alert is None for _, o in outs)
    # ...and stays on once fired, until it climbs above the exit threshold.
    t, outs = drive(mgr, 1.0, t0=t, lane_line_probs=(0.4,) * 4)
    assert outs[-1][1].alert.key == "lane_weak"
    t, outs = drive(mgr, 3.0, t0=t, lane_line_probs=(0.6,) * 4)
    assert outs[-1][1].alert.key == "lane_weak"
    t, outs = drive(mgr, 3.0, t0=t, lane_line_probs=(0.8,) * 4)
    assert outs[-1][1].alert is None


def test_alert_stays_up_for_minimum_time():
    mgr = AlertManager()
    t, _ = drive(mgr, 0.5)
    t, outs = drive(mgr, 0.5, t0=t, lane_line_probs=(0.2,) * 4)
    fired = next(tt for tt, o in outs if o.alert is not None)
    t, outs = drive(mgr, 3.0, t0=t)
    gone = next(tt for tt, o in outs if o.alert is None)
    assert gone - fired >= alerts.MIN_SHOW_S[Level.WARNING] - DT


def test_prewarning_not_given_at_standstill():
    _, outs = drive(AlertManager(), 2.0, speed=0.0,
                    lane_line_probs=(0.1,) * 4, plan_std=3.0)
    assert all(o.alert is None for _, o in outs)


def test_plan_uncertain_hysteresis():
    mgr = AlertManager()
    t, outs = drive(mgr, 1.0, plan_std=0.85)
    assert all(o.alert is None for _, o in outs)
    t, outs = drive(mgr, 1.0, t0=t, plan_std=1.5)
    assert outs[-1][1].alert.key == "plan_uncertain"
    t, outs = drive(mgr, 3.0, t0=t, plan_std=0.85)
    assert outs[-1][1].alert.key == "plan_uncertain"
    t, outs = drive(mgr, 3.0, t0=t, plan_std=0.4)
    assert outs[-1][1].alert is None


def test_low_fps_from_value_and_flag():
    _, outs = drive(AlertManager(), 2.0, fps=6.0)
    assert outs[-1][1].alert.key == "low_fps"
    _, outs = drive(AlertManager(), 2.0, fps=20.0, low_fps=True)
    assert outs[-1][1].alert.key == "low_fps"
    _, outs = drive(AlertManager(), 2.0, fps=11.0)
    assert all(o.alert is None for _, o in outs)


def test_lead_ttc_needs_confident_lead():
    _, outs = drive(AlertManager(), 1.0, lead_prob=0.2, lead_ttc=1.0)
    assert all(o.alert is None for _, o in outs)
    _, outs = drive(AlertManager(), 1.0, lead_prob=0.9, lead_ttc=1.5)
    assert outs[-1][1].alert.key == "lead_close"
    assert outs[-1][1].alert.level is Level.WARNING


def test_manual_override_and_uncalibrated_are_info():
    _, outs = drive(AlertManager(), 2.0, manual_override=True)
    assert outs[-1][1].alert.level is Level.INFO
    _, outs = drive(AlertManager(), 3.0, calibrated=False)
    assert outs[-1][1].alert.key == "uncalibrated"


def test_info_sound_cooldown():
    mgr = AlertManager()
    t = 0.0
    found = []
    for i in range(6):
        t, outs = drive(mgr, 1.0, t0=t, manual_override=True)
        found += sounds(outs)
        t, outs = drive(mgr, 1.0, t0=t)
        found += sounds(outs)
    times = [tt for tt, _ in found]
    assert len(times) >= 2
    assert all(b - a >= alerts.COOLDOWN_S[Level.INFO]
               for a, b in zip(times, times[1:]))


def test_global_gap_blocks_lower_level_but_not_escalation():
    mgr = AlertManager()
    t, _ = drive(mgr, 0.5)
    # Two warnings rise on the same tick: one sound.
    t, outs = drive(mgr, 1.0, t0=t, plan_std=2.0, lane_line_probs=(0.2,) * 4)
    assert [k for _, k in sounds(outs)] == ["lane_weak"]
    # An immediate right after still sounds.
    t, outs = drive(mgr, 0.5, t0=t, plan_std=2.0,
                    lane_line_probs=(0.2,) * 4, aeb=True)
    assert [k for _, k in sounds(outs)] == ["aeb"]


def test_codriver_off_by_default():
    _, outs = drive(AlertManager(), 3.0, fuel_range_m=1000.0,
                    rest_stop_s=10.0, damage=0.9, speed_limit_mps=10.0)
    assert all(o.alert is None for _, o in outs)


def test_codriver_ignores_none_values():
    _, outs = drive(AlertManager(codriver=True), 3.0)
    assert all(o.alert is None for _, o in outs)


def test_codriver_callouts():
    mgr = AlertManager(codriver=True)
    _, outs = drive(mgr, 1.5, fuel_range_m=70_000.0)
    assert outs[-1][1].alert.key == "fuel_low"
    assert outs[-1][1].alert.level is Level.INFO
    _, outs = drive(AlertManager(codriver=True), 1.5, fuel_range_m=20_000.0)
    assert outs[-1][1].alert.key == "fuel_critical"
    assert outs[-1][1].alert.level is Level.WARNING
    _, outs = drive(AlertManager(codriver=True), 1.5, rest_stop_s=900.0)
    assert outs[-1][1].alert.text == "Rest stop soon: 15 min"
    _, outs = drive(AlertManager(codriver=True), 1.5, damage=0.3)
    assert outs[-1][1].alert.key == "damage"


def test_codriver_fuel_hysteresis():
    mgr = AlertManager(codriver=True)
    t, _ = drive(mgr, 1.0, fuel_range_m=70_000.0)
    t, outs = drive(mgr, 5.0, t0=t, fuel_range_m=90_000.0)
    assert outs[-1][1].alert.key == "fuel_low"
    t, outs = drive(mgr, 5.0, t0=t, fuel_range_m=110_000.0)
    assert outs[-1][1].alert is None


def test_speed_limit_change_announced_not_baseline():
    mgr = AlertManager(codriver=True)
    t, outs = drive(mgr, 3.0, speed_limit_mps=22.2)  # 80 km/h baseline
    assert all(o.alert is None for _, o in outs)
    t, outs = drive(mgr, 2.0, t0=t, speed_limit_mps=16.7)  # 60 km/h
    assert outs[-1][1].alert.text == "Speed limit 60"
    assert [k for _, k in sounds(outs)] == ["speed_limit"]
    t, outs = drive(mgr, 5.0, t0=t, speed_limit_mps=16.7)
    assert outs[-1][1].alert is None
    t, outs = drive(mgr, 2.0, t0=t, speed_limit_mps=22.2)
    assert outs[-1][1].alert.text == "Speed limit 80"


def test_lane_confidence_falling_warns_a_second_before_disengage():
    """Lane-line probability falls 0.9 -> 0.2 over 10 s; the scripted model
    disengages when it drops under 0.3 (t=8.6 s)."""
    mgr = AlertManager()
    warn_t = disengage_t = None
    engaged = True
    for i in range(int(12 / DT)):
        t = i * DT
        p = max(0.2, 0.9 - 0.07 * t)
        if engaged and p < 0.3:
            engaged = False
            disengage_t = t
        out = mgr.update(t, AlertInputs(engaged=engaged, speed=22.0,
                                        lane_line_probs=(p,) * 4))
        if warn_t is None and out.alert is not None \
                and out.alert.level is Level.WARNING:
            warn_t = t
            assert out.sound is not None and out.sound.key == "lane_weak"
    assert warn_t is not None and disengage_t is not None
    assert disengage_t - warn_t >= 1.0


def test_sound_names_match_audio_registry():
    for level in Level:
        assert alerts.SOUND_BY_LEVEL[level] in audio.SOUNDS
    for name in ("engage", "disengage", "denied", "ready"):
        assert name in audio.SOUNDS


def test_play_alert_maps_levels(monkeypatch):
    played = []
    monkeypatch.setattr(audio, "play", played.append)
    audio.play_alert("info")
    audio.play_alert(Level.WARNING)
    audio.play_alert("IMMEDIATE")
    audio.play_alert("bogus")
    assert played == ["alert_info", "alert_warning", "alert_immediate"]


def test_play_missing_file_is_silent(monkeypatch, tmp_path):
    monkeypatch.setattr(audio, "asset_path", lambda n: tmp_path / n)
    audio.play("nope")
    audio.play_alert("info")
