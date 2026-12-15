"""ETS2's gamepad rack as measured on live drives: linear, no speed term.

`tests/fixtures/ets2_gamepad_rack.json` is 50 s of a recorded drive (ETS2
1.62, ViGEm gamepad, wheel-style absolute steering, zero deadzone): speed,
wheel angle and the game's steering input at 20 Hz. Over that and ten
more drives from 5 to 25 m/s the input was 1.43 times the wheel angle at
every speed, in the same frame.

The profile used to seed [3.5, 0.0015, 0]. Until the guided fit ran the
controller asked about 2.5 times too much axis, and the fit keeps the
seed's speed term, so after a fit at one speed the rack was still wrong
at every other speed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simsteer.core.learners.liveparams import LiveParams
from simsteer.games.base import get_profile

ROWS = json.loads((Path(__file__).parent / "fixtures" / "ets2_gamepad_rack.json")
                  .read_text())["rows"]
MEASURED = 1.43     # axis per radian of wheel


def gamepad_params() -> LiveParams:
    spec = get_profile("ets2").liveparams
    return LiveParams(game="ets2", device_kind="gamepad", seeds=spec.seeds,
                      gates=spec.gates, lags=spec.lags)


def test_the_recording_is_linear_and_unlagged():
    _, speed, wheel, axis = np.asarray(ROWS).T
    turning = (np.abs(wheel) > 0.003) & (np.abs(wheel) < 0.3) & (speed > 3)
    assert turning.sum() > 500
    gain = float(axis[turning] @ wheel[turning] / (wheel[turning] @ wheel[turning]))
    assert gain == pytest.approx(MEASURED, rel=0.01)
    residual = np.sqrt(np.mean((axis[turning] - gain * wheel[turning]) ** 2))
    assert residual < 0.01 * np.sqrt(np.mean(axis[turning] ** 2))
    for lo in (3, 8, 12):       # no speed term
        band = turning & (speed >= lo) & (speed < lo + 5)
        assert float(axis[band] @ wheel[band] / (wheel[band] @ wheel[band])) == pytest.approx(
            MEASURED, rel=0.01)


def test_the_seed_is_right_before_any_fit():
    """Regression: the first engaged drive steered with the seed alone."""
    lp = gamepad_params()
    assert lp.lag_frames == 0
    for speed in (5.0, 14.0, 22.0):
        assert lp.axis_for_wheel_angle(0.05, v_ego=speed) / 0.05 == pytest.approx(
            MEASURED, rel=0.02)


def test_a_fit_at_one_speed_holds_at_another():
    """Regression: the fit kept the seed's speed term, so a fit made at
    town speed asked 40% too much axis on the motorway."""
    lp = gamepad_params()
    lp.set_axis_sign(1)
    lp.begin_steering_fit()
    for _, speed, wheel, axis in ROWS:      # 3 to 16 m/s
        lp.update(axis, speed, wheel, commanded_axis=axis)
    assert lp.finish_steering_fit(), lp.fit_reason
    for speed in (8.0, 14.0, 22.0, 25.0):
        assert lp.axis_for_wheel_angle(0.05, v_ego=speed) / 0.05 == pytest.approx(
            MEASURED, rel=0.03)
