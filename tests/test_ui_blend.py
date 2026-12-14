"""The translucent overlay and HUD shapes blend only their own region of
the frame. The pixels must equal the whole-frame blend they replace."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import cv2
import numpy as np
import pytest

from simsteer.core.calibration import Calibration
from simsteer.core.constants import T_IDXS
from simsteer.core.postprocess import decode
from simsteer.ui import hud, overlay
from simsteer.ui.hud import HudRenderer, HudState


@contextmanager
def whole_frame_blend(img, x0, y0, x1, y1, alpha):
    """The reference: paint, then blend the whole painted frame over the
    whole old frame."""
    before = img.copy()
    yield
    cv2.addWeighted(img, alpha, before, 1 - alpha, 0, dst=img)


def _noise(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _decoded(curve: float, lead_x: float, lead_y: float):
    d = decode(np.zeros(1576, np.float32), np.zeros(1000, np.float32))
    t = np.asarray(T_IDXS, dtype=np.float32)
    plan = np.zeros((33, 15), dtype=np.float32)
    plan[:, 0] = 20.0 * t                      # x: 20 m/s ahead
    plan[:, 1] = curve * (20.0 * t) ** 2       # y: a constant-curvature arc
    plan[:, 6] = np.linspace(-4.0, 4.0, 33)    # accel: every wedge colour
    leads = np.zeros((3, 6, 4), dtype=np.float32)
    leads[:, 0, 0] = (lead_x, lead_x * 2, 300.0)
    leads[:, 0, 1] = (lead_y, -lead_y, 0.0)
    return replace(d, plan=plan, leads=leads,
                   lead_prob=np.array([0.9, 0.45, 0.95], dtype=np.float32))


def _both(monkeypatch, draw):
    """Run `draw` with the region blend and with the reference."""
    got = draw()
    monkeypatch.setattr(overlay, "blend_region", whole_frame_blend)
    monkeypatch.setattr(hud, "blend_region", whole_frame_blend)
    return got, draw()


@pytest.mark.parametrize("box", [
    (40, 30, 200, 90),        # inside
    (-50, -20, 120, 60),      # over the top-left corner
    (560, 300, 700, 420),     # over the bottom-right corner
    (0, 0, 639, 359),         # the whole frame
    (-300, 50, -100, 90),     # off-frame
    (700, 50, 900, 90),       # off-frame
])
def test_blend_region_matches_whole_frame_blend(box):
    x0, y0, x1, y1 = box
    got, want = _noise(360, 640), _noise(360, 640)
    for img, blend in ((got, overlay.blend_region), (want, whole_frame_blend)):
        with blend(img, x0, y0, x1, y1, 0.78):
            cv2.rectangle(img, (x0, y0), (x1, y1), (28, 30, 36), -1, cv2.LINE_AA)
            cv2.circle(img, (x0 + 8, y0 + 8), 8, (200, 30, 36), -1, cv2.LINE_AA)
    assert np.array_equal(got, want)
    if x1 < 0 or x0 >= 640:
        assert np.array_equal(got, _noise(360, 640))


def test_blend_region_blends_every_alpha_like_the_reference():
    rng = np.random.default_rng(1)
    for alpha in (0.35, 0.82, 0.85, *(0.4 + 0.5 * rng.random(50))):
        tri = rng.integers(-40, 400, (3, 2)).astype(np.int32)
        got, want = _noise(240, 320, 2), _noise(240, 320, 2)
        with overlay.blend_points(got, tri, float(alpha)):
            cv2.fillPoly(got, [tri], (40, 200, 40), lineType=cv2.LINE_AA)
        with whole_frame_blend(want, 0, 0, 0, 0, float(alpha)):
            cv2.fillPoly(want, [tri], (40, 200, 40), lineType=cv2.LINE_AA)
        assert np.array_equal(got, want), alpha


@pytest.mark.parametrize("curve,lead_x,lead_y,pitch_deg", [
    (0.0, 30.0, 0.0, 0.0),
    (0.004, 12.0, 1.5, 2.0),      # sweeps to one side, near lead
    (-0.02, 5.0, -3.0, -6.0),     # hard turn running off the frame edge
    (0.0, 80.0, 0.5, 25.0),       # horizon near the top, wedge fills the frame
])
def test_overlay_pixels_match_whole_frame_blend(monkeypatch, curve, lead_x,
                                                lead_y, pitch_deg):
    frame = _noise(720, 1280, 3)
    decoded = _decoded(curve, lead_x, lead_y)
    calib = Calibration(image_w=1280, image_h=720, fov_h_deg=70.0,
                        height_m=1.3, pitch_deg=pitch_deg)
    got, want = _both(monkeypatch,
                      lambda: overlay.draw_overlay(frame, decoded, replace(calib)))
    assert np.array_equal(got, want)
    assert not np.array_equal(got, frame)


@pytest.mark.parametrize("size", [(720, 1280), (240, 420)])
def test_hud_pixels_match_whole_frame_blend(monkeypatch, size):
    state = HudState(
        engaged=True, engaged_label="ENGAGED", banner_text="DISENGAGED",
        wizard_active=True, wizard_text="Drive straight to calibrate",
        wizard_progress=40.0, wizard_hint="keep above 30 km/h",
        warnings=["telemetry lost", "steering deadzone"], v_ego_mps=22.0,
        cal_camera_frac=0.4, cal_camera_status="WARMING",
        cal_steering_frac=1.0, cal_steering_status="READY",
        cal_fov_frac=0.0, cal_fov_status="MEASURING",
        probe_active=True, manual_override=True, lane_change="L",
        lead_following=True, aeb=True, fps=20.0, version="0.2.0")

    def draw():
        img = _noise(*size, seed=4)
        HudRenderer().draw(img, state, mode="user")
        return img

    got, want = _both(monkeypatch, draw)
    assert np.array_equal(got, want)
