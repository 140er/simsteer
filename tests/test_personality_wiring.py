"""Driving-style presets wired to the live config, settings, hotkey and saves."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from simsteer.app import hotkeys
from simsteer.app.driving_style import DrivingStyle
from simsteer.app.global_keys import KEY_HOME
from simsteer.app.personality import WHITELIST
from simsteer.app.settings import Settings
from simsteer.core.control import ControllerConfig
from simsteer.runtime.loop import certified_controller


def make(style="standard", cfg=None, **settings):
    cfg = cfg or ControllerConfig()
    style = DrivingStyle(cfg, Settings(driving_style=style, **settings))
    style.start()
    return cfg, style


def changed(before: dict, cfg: ControllerConfig) -> set[str]:
    after = asdict(cfg)
    return {k for k in after if after[k] != before[k]}


def saved(game="ets2") -> ControllerConfig:
    return ControllerConfig.load(game)


# ----- applying -----

def test_default_setting_leaves_the_config_untouched():
    before = asdict(ControllerConfig())
    cfg, style = make("standard")
    assert asdict(cfg) == before
    assert style.current() == "Standard"


def test_default_setting_leaves_a_tuned_config_untouched():
    tuned = ControllerConfig(lead_time_headway_s=2.2, max_decel_mps2=4.5)
    before = asdict(tuned)
    cfg, style = make("standard", tuned)
    assert asdict(cfg) == before


def test_relaxed_changes_exactly_the_whitelisted_fields():
    before = asdict(ControllerConfig())
    cfg, style = make("relaxed")
    assert changed(before, cfg) == set(WHITELIST)
    assert cfg.lead_time_headway_s > before["lead_time_headway_s"]
    assert style.current() == "Relaxed"


def test_assertive_never_goes_below_the_headway_floor():
    cfg, _ = make("assertive", ControllerConfig(lead_time_headway_s=1.1))
    assert cfg.lead_time_headway_s >= 1.0


def test_baseline_is_taken_before_the_preset_is_applied():
    tuned = ControllerConfig(lead_time_headway_s=2.0)
    cfg, style = make("relaxed", tuned)
    assert style.personality.baseline["lead_time_headway_s"] == 2.0
    assert cfg.lead_time_headway_s == pytest.approx(2.0 * 1.45)


# ----- Custom -----

@pytest.mark.parametrize("field", WHITELIST)
@pytest.mark.parametrize("start", ["relaxed", "standard", "assertive"])
def test_moving_a_whitelisted_slider_marks_custom(start, field):
    cfg, style = make(start)
    setattr(cfg, field, getattr(cfg, field) + 0.5)
    assert style.current() == "Custom"


def test_other_sliders_do_not_mark_custom():
    cfg, style = make("relaxed")
    cfg.max_speed_mps += 3
    cfg.lead_ttc_brake_s += 0.5
    assert style.current() == "Relaxed"


def test_selecting_a_preset_after_custom_applies_it_on_the_players_edit():
    cfg, style = make("standard")
    cfg.lead_time_headway_s = 2.0
    assert style.current() == "Custom"
    assert style.select("Relaxed") == "Relaxed"
    assert cfg.lead_time_headway_s == pytest.approx(2.0 * 1.45)
    assert style.select("Standard") == "Standard"
    assert cfg.lead_time_headway_s == 2.0


# ----- saving -----

def test_saving_writes_the_baseline_not_the_preset_values():
    base = asdict(ControllerConfig())
    cfg, style = make("relaxed")
    assert cfg.lead_time_headway_s != base["lead_time_headway_s"]
    style.save("ets2")
    on_disk = asdict(saved())
    assert {f: on_disk[f] for f in WHITELIST} == {f: base[f] for f in WHITELIST}
    # Everything else is the live value.
    assert on_disk == {**asdict(cfg), **{f: base[f] for f in WHITELIST}}


def test_saving_writes_the_tuned_baseline_not_the_preset_values():
    cfg, style = make("assertive", ControllerConfig(lead_min_gap_m=8.0))
    style.save("ets2")
    assert saved().lead_min_gap_m == 8.0


def test_a_slider_edit_under_a_preset_is_saved_and_the_rest_stays_baseline():
    base = asdict(ControllerConfig())
    cfg, style = make("relaxed")
    cfg.max_accel_mps2 = 3.3
    style.save("ets2")
    on_disk = asdict(saved())
    assert on_disk["max_accel_mps2"] == 3.3
    assert {f: on_disk[f] for f in WHITELIST if f != "max_accel_mps2"} == {
        f: base[f] for f in WHITELIST if f != "max_accel_mps2"}


def test_a_slider_edit_under_standard_is_saved():
    cfg, style = make("standard")
    cfg.lead_time_headway_s = 2.4
    style.save("ets2")
    assert saved().lead_time_headway_s == 2.4


def test_saving_does_not_change_the_live_config():
    cfg, style = make("relaxed")
    live = asdict(cfg)
    style.save("ets2")
    assert asdict(cfg) == live


def test_cycling_through_every_style_never_saves_a_preset_value():
    base = asdict(ControllerConfig())
    cfg, style = make("standard")
    for _ in range(4):
        style.cycle()
        style.save("ets2")
        on_disk = asdict(saved())
        assert {f: on_disk[f] for f in WHITELIST} == {f: base[f] for f in WHITELIST}


def test_the_certified_controller_does_not_move_with_the_style():
    cfg, style = make("standard")
    before = certified_controller(style.persistable())
    style.cycle()
    assert cfg.lead_time_headway_s != ControllerConfig().lead_time_headway_s
    assert certified_controller(style.persistable()) == before


# ----- hotkey and settings -----

def test_cycle_order_and_persistence():
    cfg, style = make("standard")
    assert style.cycle() == "Assertive"
    assert Settings.load().driving_style == "assertive"
    assert style.cycle() == "Relaxed"
    assert Settings.load().driving_style == "relaxed"
    assert style.cycle() == "Standard"
    assert Settings.load().driving_style == "standard"


def test_the_next_session_starts_in_the_saved_style():
    _, style = make("standard")
    style.select("Relaxed")
    cfg2 = ControllerConfig()
    style2 = DrivingStyle(cfg2, Settings.load())
    style2.start()
    assert style2.current() == "Relaxed"
    assert cfg2.lead_time_headway_s == pytest.approx(
        ControllerConfig().lead_time_headway_s * 1.45)


def test_unknown_style_is_rejected_and_not_saved():
    _, style = make("standard")
    with pytest.raises(ValueError):
        style.select("Reckless")
    assert Settings.load().driving_style == "standard"


def test_a_failing_settings_write_does_not_stop_the_change(monkeypatch, capsys):
    cfg, style = make("standard")

    def broken(self):
        raise OSError("disk full")

    monkeypatch.setattr(Settings, "save", broken)
    assert style.cycle() == "Assertive"
    assert "could not save" in capsys.readouterr().out


def test_hotkey_is_registered_and_can_be_disabled():
    hk = hotkeys.by_id("driving_style")
    assert hk is not None and hk.scope == "global" and hk.group == "Driving"
    assert hk.key == "Home"
    assert hotkeys.hk_enabled("driving_style", Settings())
    assert not hotkeys.hk_enabled("driving_style",
                                  Settings(disabled_hotkeys=["driving_style"]))
    # Home is not another hotkey's key.
    assert [h.id for h in hotkeys.HOTKEYS if h.key == "Home"] == ["driving_style"]


# ----- real loop -----

class ScriptedKeys:
    def __init__(self, script):
        self.script, self.n = script, 0

    def poll(self):
        self.n += 1
        return self.script.get(self.n, [])


def loop_run(monkeypatch, root, settings, *, keys=None, frames=60, gap_m=None,
             render=False):
    """Drive the real loop; returns the state and the brake output per frame."""
    import numpy as np
    from diagnostics_harness import drive

    brakes = []

    def on_frame(state):
        if state.frame == 1:
            state.pad.set_throttle_brake = lambda t, b, **kw: brakes.append((t, b))
            if gap_m is not None:
                state.decoded.lead_prob[0] = 0.95
                state.decoded.leads[0, :, 0] = gap_m
                state.decoded.leads[0, :, 2] = 22.0
                assert np.all(state.decoded.leads[0, :, 0] == gap_m)

    state = drive(monkeypatch, root, frames=frames, on_frame=on_frame, log=False,
                  settings=settings, keys=keys, render=render)
    return state, brakes


def style_settings(style):
    return Settings(no_tuner=True, no_probe=True, force_engage=True, hud_mode="dev",
                    driving_style=style)


def test_loop_applies_the_saved_style_at_session_start(monkeypatch, data_dir):
    seen = {}
    import simsteer.runtime.loop as loop

    real = loop.LongitudinalController

    def spy(cfg):
        seen["headway"] = cfg.lead_time_headway_s
        return real(cfg)

    monkeypatch.setattr(loop, "LongitudinalController", spy)
    loop_run(monkeypatch, data_dir, style_settings("relaxed"), frames=3)
    assert seen["headway"] == pytest.approx(
        ControllerConfig().lead_time_headway_s * 1.45)


def test_loop_follows_closer_when_assertive_than_relaxed(monkeypatch, data_dir):
    # Same speed as the lead, 45 m behind it: inside the Relaxed gap, outside
    # the Assertive one.
    def mean_brake(style):
        _, out = loop_run(monkeypatch, data_dir, style_settings(style), gap_m=45.0)
        assert out, "the loop wrote no pedal output"
        tail = out[len(out) // 2:]
        return sum(b for _, b in tail) / len(tail)

    relaxed, standard, assertive = (mean_brake(s) for s in
                                    ("relaxed", "standard", "assertive"))
    assert relaxed > standard >= assertive
    assert relaxed > assertive


def test_loop_hotkey_cycles_banners_and_persists(monkeypatch, data_dir):
    state, _ = loop_run(monkeypatch, data_dir, style_settings("standard"),
                        keys=ScriptedKeys({5: [KEY_HOME]}), frames=10, render=True)
    assert Settings.load().driving_style == "assertive"
    assert any(h.banner_text == "Driving style: Assertive" for h in state.hud)


def test_loop_hotkey_respects_the_disabled_registry(monkeypatch, data_dir):
    settings = style_settings("standard")
    settings.disabled_hotkeys = ["driving_style"]
    loop_run(monkeypatch, data_dir, settings,
             keys=ScriptedKeys({5: [KEY_HOME]}), frames=10)
    assert not (data_dir / "settings.json").exists() or \
        Settings.load().driving_style == "standard"


def test_loop_standard_run_matches_a_run_without_the_feature(monkeypatch, data_dir):
    # Standard gives the same pedal output as a loop where the style is never started.
    _, std = loop_run(monkeypatch, data_dir, style_settings("standard"), gap_m=45.0)
    monkeypatch.setattr(DrivingStyle, "start", lambda self: None)
    _, stock = loop_run(monkeypatch, data_dir, style_settings("standard"), gap_m=45.0)
    assert std == stock
