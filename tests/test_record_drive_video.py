"""The pure parts of tools/record_drive_video.py and the safety rules of its PowerShell wrapper."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from tools import record_drive_video as rec

ROOT = Path(__file__).resolve().parent.parent


def test_shipped_scenarios_load_and_cover_the_required_list():
    scenarios = rec.load_scenarios()
    assert {"lane_change", "overtake", "set_speed", "load_scaling", "driving_style",
            "roundabout", "exit", "junction"} <= set(scenarios)
    assert all(s.duration_s > 0 for s in scenarios.values())
    assert scenarios["lane_change"].save == "quicksave"


def _write(tmp_path, body: str) -> Path:
    p = tmp_path / "s.toml"
    p.write_text(body, encoding="utf-8")
    return p


_HEAD = 'title="t"\nsave="quicksave"\nduration_s=30\nsetup="s"\nexpect="e"\nneeds="n"\n'


@pytest.mark.parametrize("actions, message", [
    ('actions=[{at_s=5,key="f12"}]', "unknown action key"),
    ('actions=[{at_s=5,key="insert"}]', "unknown action key"),
    ('actions=[{at_s=30,key="num4"}]', "outside"),
    ('actions=[{at_s=20,key="num4"},{at_s=5,key="num6"}]', "time order"),
])
def test_scenario_validation(tmp_path, actions, message):
    with pytest.raises(ValueError, match=message):
        rec.load_scenarios(_write(tmp_path, f"[scenario.x]\n{_HEAD}{actions}\n"))


@pytest.mark.parametrize("args", [
    ["--device", "wheel"], ["--device=wheel"], ["--device"], ["--ffb-cap", "5"], ["--ffb-cap=5"],
    ["--force-engage"], ["--record", "d"], ["--source", "clip"],
])
def test_wheel_force_and_engage_bypass_are_refused(args):
    with pytest.raises(ValueError):
        rec.check_simsteer_args(args)


def test_the_arguments_the_script_uses_are_accepted():
    rec.check_simsteer_args(["--game", "ets2", "--device", "gamepad", "--no-tuner", "--log-jsonl", "x"])


def test_clip_folder_inside_an_ets2_folder_is_refused(tmp_path):
    ets2 = tmp_path / "Euro Truck Simulator 2"
    (ets2 / "clips").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside"):
        rec.check_out_dir(ets2 / "clips", [ets2])
    with pytest.raises(ValueError, match="inside"):
        rec.check_out_dir(ets2, [ets2])
    other = tmp_path / "Euro Truck Simulator 2 clips"
    other.mkdir()
    assert rec.check_out_dir(other, [ets2]) == other


def test_actions_fire_once_in_order():
    acts = (rec.Action(5, "num4"), rec.Action(5, "num6"), rec.Action(20, "home"))
    assert rec.next_actions(acts, 0, 4.9) == []
    assert [a.key for a in rec.next_actions(acts, 0, 5.0)] == ["num4", "num6"]
    assert [a.key for a in rec.next_actions(acts, 2, 100)] == ["home"]
    assert rec.next_actions(acts, 3, 100) == []


def test_log_tail_keeps_a_half_written_row_for_the_next_poll(tmp_path):
    log = tmp_path / "run.jsonl"
    tail = rec.LogTail(log)
    assert tail.poll() == []
    log.write_text('{"t": 0.0, "engaged": false}\n{"t": 0.1, "eng', encoding="utf-8")
    assert [r["t"] for r in tail.poll()] == [0.0]
    with open(log, "a", encoding="utf-8") as f:
        f.write('aged": true}\nnot json\n{"t": 0.2, "engaged": true}\n')
    assert [r["t"] for r in tail.poll()] == [0.1, 0.2]
    assert len(tail.rows) == 3


def test_engaged_seconds_counts_only_engaged_intervals():
    rows = [{"t": 0, "engaged": False}, {"t": 1, "engaged": True}, {"t": 3.5, "engaged": True},
            {"t": 4, "engaged": False}, {"t": 9, "engaged": False}]
    assert rec.engaged_seconds(rows) == 3.0
    assert rec.engaged_seconds(rows[:1]) == 0.0


def test_compose_puts_the_hud_beside_the_game_with_even_sizes():
    game = np.zeros((720, 1280, 3), np.uint8)
    hud = np.full((700, 1240, 3), 255, np.uint8)
    out = rec.compose(game, hud, max_width=1920)
    assert out.shape[0] % 2 == 0 and out.shape[1] % 2 == 0 and out.shape[1] <= 1920
    assert out.shape[1] / out.shape[0] == pytest.approx((1280 + 1240 * 720 / 700) / 720, rel=0.01)
    assert out[:, 0].max() == 0 and out[:, -1].min() == 255
    assert rec.compose(np.zeros((721, 1281, 3), np.uint8), None, 4000).shape == (720, 1280, 3)


def test_ffmpeg_command_writes_h264_yuv420p_faststart():
    cmd = rec.ffmpeg_command("ffmpeg", 1920, 540, 20, Path("a.mp4"))
    assert "libx264" in cmd and "yuv420p" in cmd and "+faststart" in cmd and "ultrafast" in cmd
    assert cmd[cmd.index("-s") + 1] == "1920x540" and cmd[-1] == "a.mp4"


def test_find_ffmpeg_rejects_a_bad_explicit_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        rec.find_ffmpeg(str(tmp_path / "nope.exe"))


def test_clip_stem_names_scenario_head_and_time():
    stem = rec.clip_stem("lane_change", "0123456789abcdef", datetime(2026, 12, 17, 17, 5, 9))
    assert stem == "lane_change-01234567-20261217-170509"


def test_list_prints_every_scenario(capsys):
    assert rec.main(["--list"]) == rec.EXIT_OK
    out = capsys.readouterr().out
    assert out.count("\n") == len(rec.load_scenarios()) and "lane_change" in out


def test_wrapper_never_opens_a_wheel_or_force_and_uses_a_temp_data_dir():
    text = (ROOT / "scripts" / "record_drive_video.ps1").read_text(encoding="utf-8")
    assert "'--device', 'gamepad'" in text
    for banned in ("'wheel'", "--ffb", "ffb_sender", "--force-engage", "vjoy"):
        assert banned not in text.lower(), banned
    assert "SIMSTEER_DATA_DIR = $data" in text
    assert "Remove-Item $data -Recurse" in text


def test_wrapper_refuses_an_ets2_out_dir_before_it_creates_anything():
    text = (ROOT / "scripts" / "record_drive_video.ps1").read_text(encoding="utf-8")
    assert text.index("Test-Inside $OutDir $f") < text.index("New-Item -ItemType Directory -Force $data")
    assert text.index("Test-Inside $OutDir $f") < text.index("New-Item -ItemType Directory -Force $OutDir")


def test_the_hud_title_matches_the_overlay_but_not_the_tuner():
    assert "SimSteer overlay".startswith(rec.HUD_TITLE)
    assert "SimSteer 0.12.0 \u2014 Euro Truck Simulator 2".startswith(rec.HUD_TITLE)
    assert not "SimSteer".startswith(rec.HUD_TITLE)


@pytest.mark.parametrize("key", ["w", "insert", "esc", "lshift", "space"])
def test_scenario_actions_cannot_press_the_throttle_load_or_engage_keys(tmp_path, key):
    body = f"[scenario.x]\n{_HEAD}actions=[{{at_s=5,key=\"{key}\"}}]\n"
    with pytest.raises(ValueError, match="unknown action key"):
        rec.load_scenarios(_write(tmp_path, body))


def test_preroll_speed_is_bounded(tmp_path):
    with pytest.raises(ValueError, match="preroll_kph"):
        rec.load_scenarios(_write(tmp_path, f"[scenario.x]\n{_HEAD}preroll_kph=120\nactions=[]\n"))
    assert rec.load_scenarios()["lane_change"].preroll_kph == 55


def test_simsteer_hotkeys_are_sent_without_scan_codes_so_the_game_does_not_see_them():
    assert {"insert", "num4", "num6", "home", "pgup", "pgdn", "end"} <= set(rec.VIRTUAL_KEYS)
    assert not set(rec.VIRTUAL_KEYS) & set(rec.SCAN_CODES)


def test_lane_change_turns_navigation_off_so_it_does_not_add_its_own_lane_changes():
    assert rec.load_scenarios()["lane_change"].settings == {"navigate": False}


def test_print_settings_gives_json(capsys):
    assert rec.main(["--print-settings", "--scenario", "lane_change"]) == rec.EXIT_OK
    assert json.loads(capsys.readouterr().out) == {"navigate": False}
    assert rec.main(["--print-settings", "--scenario", "nope"]) == rec.EXIT_SETUP
