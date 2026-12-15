"""Repo rules that used to live in REVIEW.md, enforced as checks."""
from __future__ import annotations

import ast
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REMOVED_AUTO_TUNERS = {"LiveLookahead", "LiveFov", "LiveAuthority", "LiveAnticipation"}
BINARY_SUFFIXES = (".onnx", ".pkl", ".thneed", ".mkv", ".mp4", ".log", ".jsonl")


def _parser():
    from simsteer.app.main import _build_parser
    return _build_parser(["ets2", "ac", "forza"])


def _cli_flags() -> set[str]:
    return {o for a in _parser()._actions for o in a.option_strings
            if o.startswith("--") and o != "--help"}


def _documented_flags() -> set[str]:
    text = (ROOT / "docs" / "SETUP.md").read_text(encoding="utf-8")
    table = text.split("## CLI flags", 1)[1].split("\n## ", 1)[0]
    return set(re.findall(r"^\| `(--[a-z0-9-]+)", table, re.M))


def test_cli_flags_and_the_setup_table_agree():
    flags, documented = _cli_flags(), _documented_flags()
    assert not flags - documented, f"add to the CLI flags table in docs/SETUP.md: {sorted(flags - documented)}"
    assert not documented - flags, f"in docs/SETUP.md but not accepted by simsteer: {sorted(documented - flags)}"


def test_force_engage_is_never_on_by_default():
    from simsteer.app.settings import Settings
    assert _parser().parse_args([]).force_engage is False
    assert Settings().force_engage is False


def _py_files(*parts: str):
    return sorted(p for p in ROOT.joinpath(*parts).rglob("*.py") if ".venv" not in p.parts)


def test_removed_auto_tuners_stay_removed():
    """Each of these tuned a parameter from a signal that parameter drives (FOV from
    vx/v_ego, authority from lane_k/plan_k, ...), so the loop ran away. Static knobs replace them."""
    for path in _py_files("simsteer"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef) and node.name in REMOVED_AUTO_TUNERS:
                pytest.fail(f"{path.relative_to(ROOT)}:{node.lineno} re-adds {node.name}")


def test_tests_do_not_sleep():
    """Inject a clock instead; sleeping makes tests slow and timing dependent."""
    for path in _py_files("tests"):
        if path == Path(__file__).resolve():
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if name == "sleep":
                    pytest.fail(f"{path.relative_to(ROOT)}:{node.lineno} sleeps; inject a clock")


def test_no_models_clips_or_logs_are_tracked():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.splitlines()
    bad = [p for p in tracked if p.lower().endswith(BINARY_SUFFIXES)]
    assert not bad, f"models, clips and logs stay out of git: {bad}"


BAD_VALUES = [float("nan"), float("inf"), float("-inf")]


class _FakeVJoy:
    HID_USAGE_X, HID_USAGE_Y, HID_USAGE_Z = "x", "y", "z"


class _Axes:
    def __init__(self):
        self.writes = []

    def set_axis(self, axis, value):
        self.writes.append((axis, value))


class _Stick:
    def __init__(self):
        self.calls = []

    def left_joystick_float(self, **kw):
        self.calls.append(("steer", kw["x_value_float"]))

    def right_trigger_float(self, **kw):
        self.calls.append(("throttle", kw["value_float"]))

    def left_trigger_float(self, **kw):
        self.calls.append(("brake", kw["value_float"]))

    def update(self):
        pass


def _wheel():
    from simsteer.runtime.output.wheel import Wheel
    w = Wheel.__new__(Wheel)
    w._dev, w._pyvjoy, w._engaged = _Axes(), _FakeVJoy, True
    return w


def _gamepad():
    from simsteer.runtime.output.gamepad import Gamepad
    g = Gamepad.__new__(Gamepad)
    g._pad, g._engaged = _Stick(), True
    return g


@pytest.mark.parametrize("bad", BAD_VALUES)
def test_wheel_centers_on_a_non_finite_command(bad):
    from simsteer.runtime.output.wheel import VJOY_AXIS_CTR, VJOY_AXIS_MIN
    w = _wheel()
    w.set_steering(bad)
    w.set_throttle_brake(bad, bad)
    assert w._dev.writes == [("x", VJOY_AXIS_CTR), ("y", VJOY_AXIS_MIN), ("z", VJOY_AXIS_MIN)]


@pytest.mark.parametrize("bad", BAD_VALUES)
def test_gamepad_centers_on_a_non_finite_command(bad):
    g = _gamepad()
    g.set_steering(bad)
    g.set_throttle_brake(bad, bad)
    assert g._pad.calls == [("steer", 0.0), ("throttle", 0.0), ("brake", 0.0)]


@pytest.mark.parametrize("x", [-7.0, -1.0, 0.25, 1.0, 7.0])
def test_steering_stays_within_unit_range(x):
    w, g = _wheel(), _gamepad()
    w.set_steering(x)
    g.set_steering(x)
    assert 1 <= w._dev.writes[0][1] <= 0x8000
    assert -1.0 <= g._pad.calls[0][1] <= 1.0
