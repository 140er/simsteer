from __future__ import annotations

import numpy as np
import pytest

from simsteer.ui.hud import COL_ACCENT_GREEN
from simsteer.ui.speedsign import draw_limit_sign, draw_speed_chip

BG = 60


def blank(h=72, w=1280):
    return np.full((h, w, 3), BG, np.uint8)


def changed(img):
    return (img != BG).any(axis=2)


def test_chip_draws_background_and_text():
    img = blank()
    w, h = draw_speed_chip(img, 10, 10, "SET 80", COL_ACCENT_GREEN)
    box = img[10 : 10 + h, 10 : 10 + w]
    assert changed(box).mean() > 0.9  # filled plate
    green = (box == np.asarray(COL_ACCENT_GREEN)).all(axis=2)
    assert green.sum() > 20  # glyph pixels in the requested colour
    assert not changed(img)[:, : 10].any() and not changed(img)[:, 10 + w + 1 :].any()


def test_chip_width_follows_text():
    assert draw_speed_chip(blank(), 0, 0, "SET 130")[0] > draw_speed_chip(blank(), 0, 0, "SET 5")[0]


def test_eu_sign_has_red_ring_white_face_black_number():
    img = blank(900, 1600)
    w, h = draw_limit_sign(img, 100, 100, 80, style="eu")
    box = img[100 : 100 + h, 100 : 100 + w].astype(int)
    red = (box[:, :, 2] > 150) & (box[:, :, 1] < 80)
    white = (box > 240).all(axis=2)
    dark = (box < 60).all(axis=2)
    assert red.sum() > 300
    assert white.sum() > 800
    assert dark.sum() > 60
    # Number sits inside the white disc: the centre rows have dark pixels.
    mid = dark[h // 2 - 8 : h // 2 + 8, w // 4 : 3 * w // 4]
    assert mid.any()
    # Outside the sign nothing changed.
    outside = changed(img).copy()
    outside[100 : 100 + h, 100 : 100 + w] = False
    assert not outside.any()


def test_us_sign_is_white_plate_with_border_and_words():
    img = blank(900, 1600)
    w, h = draw_limit_sign(img, 50, 40, 80.4672, units="mph", style="us")  # 50 mph
    assert h > w
    box = img[40 : 40 + h, 50 : 50 + w]
    white = (box > 240).all(axis=2)
    dark = (box < 60).all(axis=2)
    assert white.mean() > 0.55
    ring = np.ones(dark.shape, bool)
    ring[2:-2, 2:-2] = False
    assert dark[ring].mean() > 0.9  # black border ring
    assert dark[: h // 3].sum() > 40  # "SPEED LIMIT" caption
    assert dark[h // 2 :, 6:-6].sum() > 60  # number


def test_mph_converts_from_kmh():
    a, b = blank(120, 120), blank(120, 120)
    draw_limit_sign(a, 5, 5, 100, units="kmh", style="us")
    draw_limit_sign(b, 5, 5, 100, units="mph", style="us")  # shows 62
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("style", ["eu", "us"])
@pytest.mark.parametrize("size", [(1, 1), (5, 7), (20, 30), (72, 40)])
@pytest.mark.parametrize("pos", [(0, 0), (-30, -30), (10, 10), (500, 500)])
def test_tiny_images_and_offscreen_never_raise(style, size, pos):
    img = np.full((*size, 3), BG, np.uint8)
    draw_limit_sign(img, *pos, 130, style=style)
    draw_speed_chip(img, *pos, "SET 130")
    assert img.shape == (*size, 3)


@pytest.mark.parametrize("bad", [None, 0, -5, float("nan"), float("inf"), "x"])
def test_unreadable_limit_draws_nothing(bad):
    img = blank(100, 100)
    assert draw_limit_sign(img, 5, 5, bad) == (0, 0)
    assert not changed(img).any()


def test_non_image_input_is_ignored():
    draw_speed_chip(None, 0, 0, "SET 80")
    draw_limit_sign(np.zeros((0, 0, 3), np.uint8), 0, 0, 80)
    draw_limit_sign(np.zeros((10, 10), np.uint8), 0, 0, 80)
