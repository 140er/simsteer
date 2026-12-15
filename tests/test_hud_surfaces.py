from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from simsteer.ui import text
from simsteer.ui.hud import BAR_H, HudRenderer, HudState, bar_height
from simsteer.ui.state import CalibrationView

FIXTURES = Path(__file__).parent / "fixtures" / "hud_base"


def golden_cases() -> dict[str, tuple[int, str, HudState]]:
    """Renders that use only the fields that existed before the HUD surfaces."""
    cal = CalibrationView("Steering", "Drive a straight stretch", 0.4, 42, "Press Space")
    return {
        "user_1280": (
            1280,
            "user",
            HudState(engaged=True, v_ego_mps=22.0, lead_following=True, banner_text="Following"),
        ),
        "dev_cal_1280": (
            1280,
            "dev",
            HudState(
                engaged=True, v_ego_mps=13.5, calibration=cal, probe_active=True, fps=58.0,
                lookahead_s=1.25, fit_samples=4210, fit_locked=True, version="0.12",
                warnings=["Camera dark"],
            ),
        ),
        "user_640": (
            640,
            "user",
            HudState(v_ego_mps=None, manual_override=True, lane_change="L", warnings=["No lead"]),
        ),
        "dev_cal_320": (320, "dev", HudState(engaged=True, v_ego_mps=8.0, calibration=cal)),
    }


def render(width: int, mode: str, state: HudState) -> np.ndarray:
    img = np.zeros((bar_height(state, mode) + 12, width, 3), np.uint8)
    HudRenderer().draw(img, state, mode)
    return img


def font_is_dejavu() -> bool:
    return text._font(12, True).getname()[0] == "DejaVu Sans"


@pytest.mark.skipif(not font_is_dejavu(), reason="golden bars were rendered with DejaVu Sans")
@pytest.mark.parametrize("name", list(golden_cases()))
def test_default_fields_render_identical_to_the_base_bar(name):
    width, mode, state = golden_cases()[name]
    expected = cv2.imread(str(FIXTURES / f"{name}.png"))
    assert expected is not None
    assert np.array_equal(render(width, mode, state), expected)


def test_new_fields_default_to_hidden():
    s = HudState()
    assert (s.set_speed_text, s.set_speed_reason, s.speed_limit_kmh) == ("", "", None)
    assert (s.speed_limit_style, s.speed_units) == ("eu", "kmh")
    assert (s.driving_style, s.driving_style_bars) == ("", 0)


def surfaces(**fields) -> HudState:
    return HudState(engaged=True, v_ego_mps=22.0, **fields)


def count(img, color) -> int:
    return int((img == np.asarray(color)).all(axis=2).sum())


GREEN = (113, 224, 99)
BLUE = (221, 190, 64)
OFF = (80, 79, 77)
SIGN_RED = (40, 40, 200)


def test_set_speed_chip_appears_only_with_text():
    assert count(render(1280, "user", surfaces()), GREEN) == 0
    shown = render(1280, "user", surfaces(set_speed_text="SET 80"))
    assert count(shown, GREEN) > 20
    assert not shown[BAR_H:].any()


def test_limit_sign_sits_left_of_the_speed_readout_and_inside_the_bar():
    width = 1280
    img = render(width, "user", surfaces(speed_limit_kmh=80))
    red = np.argwhere((img == np.asarray(SIGN_RED)).all(axis=2))
    assert len(red)
    assert red[:, 0].min() >= 4 and red[:, 0].max() < BAR_H
    speed_left = (
        width - 18 - text.text_width("km/h   Max 90", 12) - text.text_width("79", 24, True) - 8
    )
    assert red[:, 1].max() < speed_left


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -30.0])
def test_unreadable_limit_draws_no_sign(bad):
    base = render(1280, "user", surfaces())
    assert np.array_equal(render(1280, "user", surfaces(speed_limit_kmh=bad)), base)


def test_us_sign_in_mph_converts_for_display():
    kmh = render(1280, "user", surfaces(speed_limit_kmh=88.5, speed_limit_style="us"))
    mph = render(
        1280, "user", surfaces(speed_limit_kmh=88.5, speed_limit_style="us", speed_units="mph")
    )
    assert not np.array_equal(kmh, mph)


@pytest.mark.parametrize("bars", [1, 2, 3])
def test_driving_style_lights_that_many_bars(bars):
    def style(n):
        return render(1280, "user", surfaces(driving_style="Standard", driving_style_bars=n))

    columns = np.flatnonzero((style(3) == np.asarray(BLUE)).all(axis=2).any(axis=0))
    span = slice(columns.min(), columns.max() + 1)  # the three bars, clear of the label text
    img = style(bars)[:, span]
    assert count(img, BLUE) == sum(4 * h for h in (6, 10, 14)[:bars])
    assert count(img, OFF) == sum(4 * h for h in (6, 10, 14)[bars:])


def test_driving_style_hidden_at_zero_bars_and_clamped_above_three():
    base = render(1280, "user", surfaces())
    assert np.array_equal(render(1280, "user", surfaces(driving_style="Calm")), base)
    assert count(render(1280, "user", surfaces(driving_style_bars=9)), BLUE) == 4 * (6 + 10 + 14)


def test_dev_readout_carries_the_set_speed_reason_when_it_fits():
    plain = render(1280, "dev", surfaces())
    reason = render(1280, "dev", surfaces(set_speed_reason="following cruise"))
    row = slice(BAR_H, BAR_H + 26)
    assert not np.array_equal(plain[row], reason[row])
    assert np.array_equal(plain[:BAR_H], reason[:BAR_H])
    # Too wide for the readout line: left out instead of truncating the fit numbers.
    narrow = render(320, "dev", surfaces(set_speed_reason="following cruise"))
    assert np.array_equal(narrow, render(320, "dev", surfaces()))
    # User mode never shows the reason.
    assert np.array_equal(
        render(1280, "user", surfaces(set_speed_reason="x")), render(1280, "user", surfaces())
    )


def test_narrow_bar_drops_optional_marks_before_the_assist_marks():
    full = dict(
        set_speed_text="SET 80", speed_limit_kmh=80, driving_style="Tight", driving_style_bars=3
    )
    wide = render(1280, "user", surfaces(**full))
    assert count(wide, GREEN) and count(wide, BLUE)
    for width in (420, 320):
        img = render(width, "user", surfaces(**full))
        assert count(img, GREEN) == 0 and count(img, BLUE) == 0
    # Room for the assist marks and the sign, but not for the set-speed chip and style mark.
    mid = render(420, "user", surfaces(**full))
    assert count(mid, SIGN_RED) > 0
    assert (mid[:BAR_H, :200] != 0).any()  # the status label and ACC mark are still there


@pytest.mark.parametrize("width", [260, 300, 420, 520, 599, 600, 640, 900, 1280, 1920])
@pytest.mark.parametrize("mode", ["user", "dev"])
@pytest.mark.parametrize("with_calibration", [False, True])
@pytest.mark.parametrize("style", ["eu", "us"])
def test_all_surfaces_degrade_without_overflowing_the_bar(width, mode, with_calibration, style):
    cal = CalibrationView("Steering", "Drive a straight stretch", 0.4, 42, "Press Space")
    state = surfaces(
        calibration=cal if with_calibration else None,
        warnings=["Camera dark", "No lead"],
        banner_text="Following",
        manual_override=True,
        lane_change="R",
        aeb=True,
        probe_active=True,
        set_speed_text="SET 130",
        set_speed_reason="following cruise",
        speed_limit_kmh=130,
        speed_limit_style=style,
        driving_style="Standard",
        driving_style_bars=2,
    )
    height = bar_height(state, mode)
    img = np.zeros((height + 12, width, 3), np.uint8)
    HudRenderer().draw(img, state, mode)
    assert not img[height:].any()
    assert height == BAR_H + (42 if with_calibration else 0) + (26 if mode == "dev" else 0)
