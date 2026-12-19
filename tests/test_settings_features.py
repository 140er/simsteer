from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from simsteer.app.settings import Settings

NEW_DEFAULTS = {
    "driving_style": "standard",
    "speed_mode": "manual",
    "speed_limit_offset_kmh": 0.0,
    "alerts_sound": True,
    "alerts_codriver": False,
    "load_aware": False,
    "overtake_coach": False,
    "moment_clip": False,
    "trip_report": False,
    "navigate": True,
    "navigate_speed": False,
    "navigate_turns": False,
}

OLD_STYLE = {
    "game": "ets2", "device": "wheel", "passive_fit": True, "no_probe": False,
    "force_engage": False, "forza_port": 7777, "vjoy_device": 2,
    "max_width": 1200, "no_tuner": False, "no_gamepad": False,
    "hud_mode": "dev", "disabled_hotkeys": ["hud"],
}


def write_settings(data_dir, values):
    (data_dir / "settings.json").write_text(json.dumps(values), encoding="utf-8")


def test_defaults():
    assert {k: v for k, v in asdict(Settings()).items() if k in NEW_DEFAULTS} == NEW_DEFAULTS


def test_old_settings_file_loads_unchanged_apart_from_new_defaults(data_dir, capsys):
    write_settings(data_dir, OLD_STYLE)

    loaded = asdict(Settings.load())

    assert {k: loaded[k] for k in OLD_STYLE} == OLD_STYLE
    assert {k: loaded[k] for k in NEW_DEFAULTS} == NEW_DEFAULTS
    assert set(loaded) == set(OLD_STYLE) | set(NEW_DEFAULTS)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("name,value", [
    ("driving_style", "relaxed"), ("driving_style", "assertive"),
    ("speed_mode", "cruise"), ("speed_mode", "limit"),
    ("speed_limit_offset_kmh", -20.0), ("speed_limit_offset_kmh", 30),
    ("speed_limit_offset_kmh", 7.5),
    ("alerts_sound", False), ("alerts_codriver", True), ("load_aware", True),
    ("overtake_coach", True), ("moment_clip", True), ("trip_report", True),
])
def test_valid_values_load(data_dir, capsys, name, value):
    write_settings(data_dir, {name: value})

    loaded = getattr(Settings.load(), name)

    assert loaded == value
    assert type(loaded) is type(NEW_DEFAULTS[name])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("name,value", [
    ("driving_style", "aggressive"), ("driving_style", "Relaxed"),
    ("driving_style", ""), ("driving_style", 1), ("driving_style", None),
    ("speed_mode", "auto"), ("speed_mode", "LIMIT"), ("speed_mode", True),
    ("speed_limit_offset_kmh", -20.5), ("speed_limit_offset_kmh", 30.5),
    ("speed_limit_offset_kmh", 1000), ("speed_limit_offset_kmh", "5"),
    ("speed_limit_offset_kmh", None), ("speed_limit_offset_kmh", True),
    ("alerts_sound", "yes"), ("alerts_sound", 0), ("alerts_codriver", 1),
    ("load_aware", "true"), ("overtake_coach", None), ("moment_clip", []),
    ("trip_report", {}),
])
def test_invalid_values_fall_back_with_warning(data_dir, capsys, name, value):
    write_settings(data_dir, {name: value, "max_width": 1200})

    loaded = Settings.load()

    assert getattr(loaded, name) == NEW_DEFAULTS[name]
    assert loaded.max_width == 1200
    warning = capsys.readouterr().out.splitlines()
    assert len(warning) == 1
    assert "warning" in warning[0].lower()
    assert name in warning[0]


def test_round_trip(data_dir, capsys):
    settings = Settings(
        driving_style="assertive", speed_mode="limit", speed_limit_offset_kmh=-5.5,
        alerts_sound=False, alerts_codriver=True, load_aware=True,
        overtake_coach=True, moment_clip=True, trip_report=True)

    settings.save()

    assert json.loads((data_dir / "settings.json").read_text(encoding="utf-8")) == asdict(settings)
    assert Settings.load() == settings
    assert capsys.readouterr().out == ""


def test_override_is_runtime_only(data_dir):
    settings = Settings(driving_style="relaxed", speed_mode="cruise")
    settings.override(driving_style="assertive", load_aware=True)

    assert settings.driving_style == "assertive" and settings.load_aware
    settings.save()

    saved = json.loads((data_dir / "settings.json").read_text(encoding="utf-8"))
    assert saved["driving_style"] == "relaxed"
    assert saved["load_aware"] is False
    assert saved["speed_mode"] == "cruise"


def test_set_persistent_replaces_override(data_dir):
    settings = Settings()
    settings.override(speed_mode="limit")
    settings.set_persistent(speed_mode="cruise", speed_limit_offset_kmh=10.0)

    settings.save()

    loaded = Settings.load()
    assert (loaded.speed_mode, loaded.speed_limit_offset_kmh) == ("cruise", 10.0)
