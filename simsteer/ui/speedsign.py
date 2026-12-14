"""Set-speed chip and speed-limit signs for the HUD.

Standalone drawing helpers on BGR uint8 images. Positions are the top-left
corner; everything clips safely on tiny frames.
"""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np

from simsteer.ui.hud import COL_ACCENT_GREEN
from simsteer.ui.text import draw_text, text_width

SignStyle = Literal["eu", "us"]

COL_CHIP_BG = (51, 50, 48)
COL_SIGN_WHITE = (255, 255, 255)
COL_SIGN_RED = (40, 40, 200)
COL_SIGN_BLACK = (20, 20, 20)

CHIP_H = 21
SIGN_SIZE = 56  # EU disc diameter; the US plate is 0.8 x this wide, 1.2 x tall


def _usable(img) -> bool:
    return isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 3 and img.size > 0


def draw_speed_chip(img, x: int, y: int, text: str, color=COL_ACCENT_GREEN) -> tuple[int, int]:
    """A small label such as "SET 80". Returns (width, height) for layout."""
    size, pad = 12, 6
    w, h = text_width(text, size, True) + 2 * pad, CHIP_H
    if not _usable(img):
        return w, h
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), COL_CHIP_BG, -1)
    draw_text(img, text, x + pad, y + 2, color, size, True)
    return w, h


def _fit_number(number: str, max_w: int, size: int) -> int:
    while size > 8 and text_width(number, size, True) > max_w:
        size -= 1
    return size


def _centered(img, text: str, cx: int, cy: int, max_w: int, size: int, color) -> None:
    size = _fit_number(text, max_w, size)
    w = text_width(text, size, True)
    draw_text(img, text, cx - w // 2, cy - round(size * 0.72), color, size, True)


def draw_limit_sign(
    img, x: int, y: int, limit_kmh: float, units: str = "kmh", style: SignStyle = "eu"
) -> tuple[int, int]:
    """Posted-limit sign inside the box at (x, y). Returns (width, height).

    `limit_kmh` is converted for display when `units` is "mph" (ATS roads),
    so callers always pass the same unit. Unreadable values draw nothing.
    """
    try:
        value = float(limit_kmh)
    except (TypeError, ValueError):
        return 0, 0
    if not math.isfinite(value) or value <= 0:
        return 0, 0
    shown = value / 1.609344 if units == "mph" else value
    number = f"{shown:.0f}"
    if style == "us":
        w, h = round(SIGN_SIZE * 0.8), round(SIGN_SIZE * 1.2)
        if not _usable(img):
            return w, h
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), COL_SIGN_WHITE, -1)
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), COL_SIGN_BLACK, 2)
        cx = x + w // 2
        _centered(img, "SPEED", cx, y + 9, w - 8, 9, COL_SIGN_BLACK)
        _centered(img, "LIMIT", cx, y + 20, w - 8, 9, COL_SIGN_BLACK)
        _centered(img, number, cx, y + round(h * 0.68), w - 8, 28, COL_SIGN_BLACK)
        return w, h
    d = SIGN_SIZE
    if not _usable(img):
        return d, d
    c = (x + d // 2, y + d // 2)
    cv2.circle(img, c, d // 2 - 2, COL_SIGN_RED, -1, cv2.LINE_AA)
    cv2.circle(img, c, round(d * 0.36), COL_SIGN_WHITE, -1, cv2.LINE_AA)
    inner = round(d * 0.7)
    _centered(img, number, c[0], c[1] + 1, inner, 24 if len(number) < 3 else 20, COL_SIGN_BLACK)
    return d, d
