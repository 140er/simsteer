"""The trailer chip text and its drawing."""
from __future__ import annotations

import math

import numpy as np
import pytest

from simsteer.ui.loadchip import CHIP_H, COL_CHIP_BG, chip_text, draw_load_chip


@pytest.mark.parametrize("attached,mass,expected", [
    (True, 38000.0, "Trailer 38 t"),
    (True, 38400.0, "Trailer 38 t"),
    (True, 38600.0, "Trailer 39 t"),
    (True, 1200.0, "Trailer 1 t"),
    (True, 0.0, "Empty trailer"),
    (True, 300.0, "Empty trailer"),
    (False, 38000.0, ""),
    (None, 38000.0, ""),
    (True, None, ""),
    (True, math.nan, ""),
    (True, -1.0, ""),
    (True, "x", ""),
])
def test_chip_text(attached, mass, expected):
    assert chip_text(attached, mass) == expected


def test_chip_draws_background_and_text_pixels():
    img = np.zeros((72, 1280, 3), np.uint8)
    width = draw_load_chip(img, 400, 10, "Trailer 38 t")
    assert width > 40
    assert tuple(img[11, 401]) == COL_CHIP_BG
    assert tuple(img[10 + CHIP_H - 1, 400 + width - 1]) == COL_CHIP_BG
    region = img[10:10 + CHIP_H, 400:400 + width].reshape(-1, 3)
    assert (region != np.asarray(COL_CHIP_BG)).any(axis=1).sum() > 20  # glyph pixels
    outside = img.copy()
    outside[10:10 + CHIP_H, 400:400 + width] = 0
    assert not outside.any()


def test_blank_text_draws_nothing():
    img = np.zeros((72, 200, 3), np.uint8)
    assert draw_load_chip(img, 5, 5, "") == 0
    assert not img.any()


@pytest.mark.parametrize("x,y", [(-50, -5), (190, 60), (500, 500), (-500, 0)])
def test_clipping_never_raises(x, y):
    for shape in ((72, 200, 3), (1, 1, 3), (0, 0, 3), (5, 5, 3)):
        draw_load_chip(np.zeros(shape, np.uint8), x, y, "Trailer 38 t")


def test_non_image_is_ignored():
    assert draw_load_chip(None, 0, 0, "Empty trailer") == 0
    assert draw_load_chip(np.zeros((10, 10), np.uint8), 0, 0, "Empty trailer") == 0

