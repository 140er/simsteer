"""The device camera hook: off unless asked for, and paced to the model."""

import pytest

from simsteer.app.main import _build_parser
from simsteer.runtime.device_frames import period_for


def test_hook_is_off_by_default():
    assert _build_parser(["ets2"]).parse_args([]).device_camera_hook is False
    assert _build_parser(["ets2"]).parse_args(["--device-camera-hook"]).device_camera_hook is True


def test_help_warns_about_frame_rate():
    text = " ".join(_build_parser(["ets2"]).format_help().split())
    assert "--device-camera-hook" in text
    assert "costs FPS" in text


@pytest.mark.parametrize("shown, period, device_fps", [
    (60, 4, 20.0),      # 80 rendered to show 60
    (120, 7, 20.0),
    (30, 3, 15.0),
    (144, 8, 20.6),
])
def test_period_gives_the_model_rate(shown, period, device_fps):
    assert period_for(shown, 20) == period
    assert shown / (period - 1) == pytest.approx(device_fps, abs=0.05)


def test_calibration_from_another_picture_is_called_out():
    from simsteer.core.calibration import Calibration
    from simsteer.runtime.loop import calibration_mismatch

    calib = Calibration(image_w=1280, image_h=708)
    assert calibration_mismatch(calib, (708, 1280, 3)) is None
    message = calibration_mismatch(calib, (720, 1280, 3))
    assert "1280x708" in message and "1280x720" in message and "recalibrate" in message
