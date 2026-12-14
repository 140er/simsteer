"""Bends get the steering they need without raising the gain on straights."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from simsteer.calib.flow import contexts_match
from simsteer.core.constants import IDX_N, NUM_LANE_LINES, PLAN_WIDTH, T_IDXS
from simsteer.core.control import ControllerConfig, LateralController
from simsteer.core.postprocess import desired_curvature_lag_adjusted

T = np.asarray(T_IDXS)
SPEED = 22.


def decoded(curvature=0., *, centre=0., model_speed=SPEED, width=3.75, prob=1., heading=0.):
    """A steady plan of `curvature` with the lane centre `centre` m to the left."""
    plan = np.zeros((IDX_N, PLAN_WIDTH))
    plan[:, 3] = model_speed
    plan[:, 11] = model_speed * curvature * T + heading
    plan[:, 14] = model_speed * curvature
    lanes = np.zeros((NUM_LANE_LINES, IDX_N, 2))
    lanes[1, :, 0], lanes[2, :, 0] = centre + width / 2, centre - width / 2
    return SimpleNamespace(plan=plan, desire_state=np.zeros(8), lane_lines=lanes,
                           lane_lines_prob=np.full(NUM_LANE_LINES, prob))


def settled_command(cfg, plan, frames=200):
    ctrl = LateralController(cfg)
    for _ in range(frames):
        axis = ctrl.compute(plan, SPEED)
    return axis, ctrl


def test_a_slow_reading_model_no_longer_halves_the_bend():
    """Regression: with the plan's own speed under one term and telemetry
    speed under the other, a model reading speed 12% low got 76% of a
    steady bend. One speed under both gives the 88% the plan holds."""
    plan = decoded(.005, model_speed=.88 * SPEED).plan
    k = 0.
    for _ in range(200):
        k = desired_curvature_lag_adjusted(plan, SPEED, .3, k, extra_buffer_s=0.,
                                           dt=.05, lat_jerk_max_mps3=5.)
    assert k == pytest.approx(.88 * .005, rel=1e-3)


def learner(**config):
    from simsteer.core.learners.curvegain import CurveGainLearner
    cfg = ControllerConfig(**config)
    return cfg, CurveGainLearner(cfg)


def feed(learn, plan, seconds=10., **kwargs):
    kwargs = {"speed": SPEED, "engaged": True, "lane_change": False, "saturated": False,
              **kwargs}
    return any([learn.update(dt=.05, decoded=plan, **kwargs)
                for _ in range(round(seconds / .05))])


@pytest.mark.parametrize("turn", [1, -1])
def test_running_wide_raises_the_gain_and_cutting_in_lowers_it(turn):
    cfg, learn = learner()
    # The lane centre on the turn's side: the truck is on the outside.
    assert feed(learn, decoded(turn * .004, centre=turn * .8))
    wide = cfg.learned_curve_gain
    assert 1.1 < wide < 1.4
    assert learn.last_outside_m == pytest.approx(.8)
    feed(learn, decoded(turn * .004, centre=-turn * .8), seconds=20.)
    assert cfg.learned_curve_gain < wide - .2


def test_the_gain_stays_within_its_bounds():
    from simsteer.core.learners.curvegain import GAIN_MAX, GAIN_MIN
    cfg, learn = learner()
    feed(learn, decoded(.004, centre=3.), seconds=600.)
    assert cfg.learned_curve_gain == GAIN_MAX
    feed(learn, decoded(.004, centre=-3.), seconds=600.)
    assert cfg.learned_curve_gain == GAIN_MIN


@pytest.mark.parametrize("reason,plan,kwargs", [
    ("off", decoded(.004, centre=.8), {}),
    ("disengaged", decoded(.004, centre=.8), {"engaged": False}),
    ("slow", decoded(.004, centre=.8), {"speed": 5.}),
    ("lc", decoded(.004, centre=.8), {"lane_change": True}),
    ("sat", decoded(.004, centre=.8), {"saturated": True}),
    ("straight", decoded(0., centre=.8), {}),
    ("no-lane", decoded(.004, centre=.8, prob=.2), {}),
    ("no-lane", decoded(.004, centre=.8, width=9.), {}),
    ("centred", decoded(.004, centre=.1), {}),
])
def test_the_gain_holds_when_the_offset_means_something_else(reason, plan, kwargs):
    cfg, learn = learner(auto_curve_gain=reason != "off", learned_curve_gain=1.2)
    assert not feed(learn, plan, **kwargs)
    assert cfg.learned_curve_gain == 1.2
    assert learn.last_reason == reason


def test_turn_in_and_a_change_of_direction_are_not_learned_from():
    cfg, learn = learner()
    assert not feed(learn, decoded(.004, centre=.8), seconds=1.4)
    assert learn.last_reason == "entry"
    # An S-bend restarts the wait.
    assert not feed(learn, decoded(-.004, centre=-.8), seconds=1.4)
    assert cfg.learned_curve_gain == 1.


def test_a_straight_keeps_gain_one_and_a_bend_gets_the_learned_gain():
    plain = ControllerConfig(auto_curve_gain=False)
    boosted = ControllerConfig(learned_curve_gain=1.5)
    # A straight with a heading error to steer out: the same command.
    recovery = decoded(0., heading=.004)
    base, _ = settled_command(plain, recovery)
    same, ctrl = settled_command(boosted, recovery)
    assert base != 0. and same == base
    assert ctrl.last_curve_gain == 1.
    bend = decoded(.004)
    base, _ = settled_command(plain, bend)
    more, ctrl = settled_command(boosted, bend)
    assert ctrl.last_curve_gain == pytest.approx(1.5)
    assert math.tan(more / 10.) == pytest.approx(1.5 * math.tan(base / 10.), rel=1e-3)


def test_the_gain_fades_in_rather_than_stepping():
    ctrl = LateralController(ControllerConfig(learned_curve_gain=1.5))
    gains = []
    for _ in range(40):
        ctrl.compute(decoded(.004), SPEED)
        gains.append(ctrl.last_curve_gain)
    assert gains[0] < 1.1 and gains[-1] == pytest.approx(1.5, abs=.01)
    assert max(np.diff(gains)) < .1
    ctrl.reset()
    assert ctrl.last_curve_gain == 1. and ctrl.curve_weight == 0.


def test_a_saved_gain_out_of_range_is_refused(tmp_path):
    path = tmp_path / "controller.json"
    ControllerConfig(learned_curve_gain=1.3).save(path=path)
    assert ControllerConfig.load(path=path).learned_curve_gain == 1.3
    ControllerConfig(learned_curve_gain=5.).save(path=path)
    assert ControllerConfig.load(path=path).learned_curve_gain == 1.


def test_learning_the_gain_does_not_revoke_a_passed_check():
    def context(**controller):
        base = {"steer_authority": 1.0, "curvature_anticipation_s": 0.0}
        return {"camera": {"simple_warp": True},
                "controls": {"controller": {**base, **controller}}}
    old_certificate = context()     # saved before these fields existed
    assert contexts_match(old_certificate, context(
        auto_curve_gain=True, learned_curve_gain=1.4, steer_deadband_mps2=.03))
    assert not contexts_match(old_certificate, context(steer_authority=1.2))


def jitter_run(deadband, amplitude):
    ctrl = LateralController(ControllerConfig(steer_deadband_mps2=deadband))
    out = []
    for frame in range(200):
        k = .002 + amplitude * (1 if frame % 2 else -1)
        ctrl.compute(decoded(k), SPEED)
        out.append(ctrl.last_curvature)
    return np.asarray(out[100:])


def test_the_deadband_swallows_jitter_but_not_the_request():
    band = .03 / SPEED ** 2
    loose = jitter_run(0., .4 * band)
    calm = jitter_run(.03, .4 * band)
    assert np.ptp(loose) == pytest.approx(.8 * band, rel=.2)
    assert np.ptp(calm) < .1 * np.ptp(loose)
    assert calm.mean() == pytest.approx(.002, abs=.2 * band)
    # A held request is met in full, not left at the band's edge.
    _, ctrl = settled_command(ControllerConfig(), decoded(.002))
    assert ctrl.last_curvature == pytest.approx(.002, abs=1e-7)


def test_a_real_steering_move_passes_the_deadband_without_lag():
    def ramp(deadband):
        ctrl = LateralController(ControllerConfig(steer_deadband_mps2=deadband))
        out = []
        for frame in range(40):
            ctrl.compute(decoded(.006 if frame >= 5 else 0.), SPEED)
            out.append(ctrl.last_curvature)
        return np.asarray(out)
    free, held = ramp(0.), ramp(.03)
    assert np.max(np.abs(free - held)) <= .03 / SPEED ** 2 + 1e-12


def test_tire_slip_compensation_applies_in_bends_only():
    from simsteer.testing.lateral_sim import Fit, trusted_live_params

    def command(plan, yaw_rate, **config):
        ctrl = LateralController(ControllerConfig(steer_deadband_mps2=0., **config),
                                 trusted_live_params(Fit()))
        ctrl.last_understeer_gradient = .001      # 1.48 at this speed
        for _ in range(100):
            axis = ctrl.compute(plan, SPEED, actual_wheel_angle=0., actual_yaw_rate=yaw_rate,
                                wheel_sign=1.)
        return axis
    straight = decoded(0., heading=.004)
    assert command(straight, 0.) == pytest.approx(
        command(straight, 0., understeer_enabled=False))
    bend = decoded(.004)
    assert command(bend, .004 * SPEED) > 1.4 * command(
        bend, .004 * SPEED, understeer_enabled=False)
