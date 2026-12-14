"""Small trailer chip for the status bar ("Trailer 38 t" / "Empty trailer").

Drawing only: the loop supplies the text. Clips safely on tiny frames.
"""

from __future__ import annotations

import math

import numpy as np

from simsteer.ui.text import draw_text, text_width

COL_CHIP_BG = (51, 50, 48)  # BGR, same as the status-bar marks
COL_CHIP_FG = (95, 220, 240)  # BGR amber
CHIP_H = 21
_PAD = 7
_SIZE = 12
# Below this the cargo is rounded to 0 t, which reads as empty.
_EMPTY_KG = 500.0


def chip_text(trailer_attached: bool | None, cargo_mass_kg: float | None) -> str:
    """Chip label; blank with no trailer or an unreadable mass."""
    if not trailer_attached:
        return ""
    try:
        mass = float(cargo_mass_kg)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(mass) or mass < 0.0:
        return ""
    if mass < _EMPTY_KG:
        return "Empty trailer"
    return f"Trailer {int(mass / 1000.0 + 0.5)} t"


def draw_load_chip(img, x: int, y: int, text: str) -> int:
    """Draw the chip at (x, y), top-left; returns its width (0 if nothing drawn)."""
    if not text or not isinstance(img, np.ndarray) or img.ndim != 3:
        return 0
    width = text_width(text, _SIZE, True) + 2 * _PAD
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img.shape[1], x + width), min(img.shape[0], y + CHIP_H)
    if x1 <= x0 or y1 <= y0:
        return 0
    img[y0:y1, x0:x1] = COL_CHIP_BG
    draw_text(img, text, x + _PAD, y + 2, COL_CHIP_FG, _SIZE, True)
    return width
