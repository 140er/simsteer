"""The device view the game draws next to the cab view in every frame."""

import pytest

from simsteer.games.ets2_device import DeviceViewSetup, views_config, write_views
from simsteer.runtime.device_frames import DeviceFrames, DeviceView, unsqueezed, view_steps_for


def test_config_matches_what_the_game_accepted():
    # The values the game loaded and drove with on the test VM (ETS2 1.62.4.2).
    text = views_config()
    assert " normalized_ui_x: 0.000000\n normalized_ui_width: 0.666667\n" in text
    assert " monitors: 2\n monitors[0]: .simsteer.cab\n monitors[1]: .simsteer.device\n" in text
    cab, device = text.split("monitor_config : ")[1:]
    assert " normalized_x: 0.000000\n normalized_y: 0.000000\n" in cab
    assert " normalized_width: 0.666667\n normalized_height: 1.000000\n" in cab
    assert " heading_offset: -6.500000\n" in cab
    assert " horizontal_fov_override: 106.000000\n vertical_fov_override: 73.400000\n" in cab
    assert " render_interior: true\n" in cab
    assert " normalized_x: 0.666667\n normalized_y: 0.000000\n" in device
    assert " normalized_width: 0.333333\n normalized_height: 0.500000\n" in device
    assert " camera_space_offset: (0.700000, -0.450000, -1.500000)\n" in device
    assert " heading_offset: 0.000000\n pitch_offset: 6.700000\n" in device
    assert " horizontal_fov_override: 71.000000\n vertical_fov_override: 43.800000\n" in device
    assert " render_interior: false\n" in device


def test_the_reader_copies_and_shows_the_parts_the_config_draws():
    setup, view = DeviceViewSetup(), DeviceView()
    assert view.rect == pytest.approx((setup.cab_width, 0.0, 1 - setup.cab_width, setup.device_height))
    assert view.show == pytest.approx((setup.cab_width, 1.0))


@pytest.mark.parametrize("size, square", [((426, 360), (640, 360)), ((640, 240), (640, 360)),
                                          ((1280, 720), (1280, 720))])
def test_squeezed_frames_grow_back_to_their_shape(size, square):
    assert unsqueezed(*size, 16 / 9) == square


def test_write_views_switches_the_mode_and_keeps_the_originals(tmp_path):
    (tmp_path / "config.cfg").write_text('uset r_vsync "1"\nuset r_multimon_mode "0"\n', encoding="utf-8")
    (tmp_path / "multimon_config.sii").write_text("theirs", encoding="utf-8")
    assert write_views(tmp_path) is True
    assert 'uset r_multimon_mode "4"' in (tmp_path / "config.cfg").read_text(encoding="utf-8")
    assert (tmp_path / "config.cfg.simsteer-backup").read_text(encoding="utf-8").endswith('"0"\n')
    assert (tmp_path / "multimon_config.sii.simsteer-backup").read_text(encoding="utf-8") == "theirs"
    assert (tmp_path / "multimon_config.sii").read_text(encoding="utf-8") == views_config()
    assert write_views(tmp_path) is False


def test_view_frames_are_three_game_steps_apart_at_any_frame_rate():
    assert view_steps_for(20) == 3
    frames = DeviceFrames(view=DeviceView())
    assert frames.period == 3 and frames.fixed_period == 3


def test_view_option_is_off_by_default():
    from simsteer.app.main import _build_parser

    parser = _build_parser(["ets2"])
    assert parser.parse_args([]).device_camera_view is False
    assert parser.parse_args(["--device-camera-view"]).device_camera_view is True
    assert "costs FPS" in " ".join(parser.format_help().split())
