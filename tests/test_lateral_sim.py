"""The closed-loop lateral simulator, and what the controller must do in it."""

from __future__ import annotations

import numpy as np
import pytest

from simsteer.core.control import ControllerConfig
from simsteer.core.learners.curvegain import curvature_ahead, lane_centre
from simsteer.testing.lateral_metrics import KINDS, classify, reversals, segment_stats
from simsteer.testing.lateral_sim import (
    Perception, Plant, Road, Segment, StandInModel, live_learners, simulate,
)

LAP = (Segment("straight", 350.), Segment("medium", 300., -1 / 250.),
       Segment("straight", 350.), Segment("tight", 140., 1 / 80.),
       Segment("straight", 300.))


def second_lap(seed=0, *, learn=True, **kwargs):
    cfg = kwargs.pop("controller", None) or ControllerConfig()
    road = Road(LAP * 2)
    run = simulate(controller=cfg, road=road, seed=seed,
                   on_frame=live_learners(cfg) if learn else None, **kwargs)
    lap2 = run.s >= road.length / 2
    return segment_stats(run.t[lap2], run.kind[lap2], run.offset[lap2], run.commanded_k[lap2],
                         run.driven_k[lap2], run.axis[lap2], needed_k=run.road_k[lap2],
                         turn_sign=1), cfg


def test_reversals_count_direction_changes_beyond_the_threshold():
    assert reversals([0., .01, .02, .01, 0., .01], threshold=.004) == 2
    assert reversals([0., .001, 0., .001, 0.], threshold=.004) == 0
    assert reversals(np.linspace(0., 1., 50), threshold=.004) == 0
    assert reversals([], threshold=.004) == 0


def test_segments_are_classified_by_radius():
    kinds = classify([0., 1 / 2000., -1 / 800., 1 / 250., -1 / 80.])
    assert [KINDS[k] for k in kinds] == ["straight", "straight", "sweeping", "medium", "tight"]


def test_road_ramps_curvature_and_slows_for_bends():
    road = Road(LAP)
    assert road.curvature(175.) == 0. and road.curvature(500.) == pytest.approx(-1 / 250.)
    assert np.max(np.abs(np.diff(road.k))) < 1 / 80. / 20.      # a ramp, not a step
    assert road.speed(175.) == pytest.approx(22.)
    assert road.speed(1070.) ** 2 / 80. <= 2.0 + 1e-6
    assert KINDS[road.kind_at(500.)] == "medium" and KINDS[road.kind_at(1070.)] == "tight"
    assert KINDS[road.kind_at(175.)] == "straight"


def test_stand_in_model_reads_the_road_and_the_lane():
    road = Road(LAP)
    quiet = dict(offset_noise_m=0., heading_noise_rad=0., heading_jitter_rad=0.)
    model = StandInModel(road, Perception(**quiet), np.random.default_rng(0))
    # In the middle of the right-hand bend, half a metre left of centre.
    decoded = model.decode(500., .5, 0., 22.)
    assert lane_centre(decoded) == pytest.approx(-.5)
    on_centre = model.decode(500., 0., 0., 22.)
    assert on_centre.plan[5, 14] / 22. == pytest.approx(-1 / 250., rel=.02)
    # A compressed lateral world reads everything that much smaller,
    low = StandInModel(road, Perception(lateral_scale=.7, **quiet), np.random.default_rng(0))
    assert lane_centre(low.decode(500., .5, 0., 22.)) == pytest.approx(-.35)
    # and a model reading speed low lays less yaw into each second.
    slow = StandInModel(road, Perception(speed_ratio=.88, **quiet), np.random.default_rng(0))
    assert (curvature_ahead(slow.decode(500., 0., 0., 22.).plan, 22.)
            == pytest.approx(.88 * -1 / 250., rel=.02))


@pytest.mark.parametrize("perception", [{"speed_ratio": .88}, {"lateral_scale": .7}])
def test_bends_are_held_when_the_plan_reads_curvature_low(perception):
    """The reported fault: fine on straights, wide in every bend."""
    before, _ = second_lap(controller=ControllerConfig(auto_curve_gain=False),
                           perception=Perception(**perception))
    after, cfg = second_lap(perception=Perception(**perception))
    assert before["medium"].offset_outside_m > .6       # the fault is there without it
    assert cfg.learned_curve_gain > 1.1
    for kind in ("medium", "tight"):
        assert after[kind].offset_rms_m < .4 * before[kind].offset_rms_m, kind
        assert abs(after[kind].offset_outside_m) < .25, kind


def test_the_curve_gain_does_not_stir_the_straights_like_authority_does():
    low = Perception(lateral_scale=.7)
    authority, _ = second_lap(controller=ControllerConfig(
        steer_authority=1.5, auto_curve_gain=False), perception=low)
    learned, _ = second_lap(perception=low)
    assert learned["straight"].reversals_per_min < .75 * authority["straight"].reversals_per_min
    assert learned["straight"].steer_rate_rms < .85 * authority["straight"].steer_rate_rms


def test_a_true_plan_is_left_alone():
    stats, cfg = second_lap()
    assert cfg.learned_curve_gain == pytest.approx(1., abs=.06)
    assert stats["straight"].offset_rms_m < .2
    for kind in ("medium", "tight"):
        assert stats[kind].offset_rms_m < .3, kind


def test_the_wheel_profile_plant_drives_too():
    from simsteer.testing.lateral_sim import Fit
    stats, _ = second_lap(plant=Plant.wheel(), fit=Fit(rack_a=1.41, rack_b=0.))
    assert stats["medium"].offset_rms_m < .3
    assert stats["medium"].driven_k / stats["medium"].needed_k == pytest.approx(1., abs=.05)


def test_curve_report_reads_a_run_log(tmp_path):
    """A log written from a simulated drive comes back as the same story."""
    import json

    from tools.curve_report import analyse, flatten, median_report
    run = simulate(road=Road(LAP), perception=Perception(speed_ratio=.88),
                   controller=ControllerConfig(auto_curve_gain=False))
    path = tmp_path / "run.jsonl"
    with path.open("w") as f:
        for i in range(0, len(run.t), 5):
            f.write(json.dumps({
                "t": float(run.t[i]), "engaged": True, "telemetry": "ok", "model_fresh": True,
                "actual_speed_mps": float(run.speed[i]),
                # A game whose yaw sign is the other way round.
                "actual_yaw_rad_s": float(-run.speed[i] * run.driven_k[i]),
                "curvature": float(run.commanded_k[i]), "steer_axis": float(run.axis[i]),
                "wheel_angle": float(run.wheel[i]), "lane_offset_m": float(run.offset[i]),
                "lane_width_m": 3.75, "pose_vx": float(.88 * run.speed[i]),
                "frame_ms": 12.}) + "\n")
        f.write(json.dumps({"t": float(run.t[-1]) + .05, "engaged": False}) + "\n")
    report = analyse(path)
    assert report["cause"]["model_over_telemetry_speed"] == pytest.approx(.88)
    assert report["cause"]["wheel_over_driven_in_bends"] == pytest.approx(1., abs=.05)
    assert report["segments"]["medium"]["offset_outside_m"] > .4     # runs wide
    assert report["segments"]["straight"]["reversals_per_min"] > 0
    assert report["timing"]["model_hz"] == pytest.approx(20., rel=.02)
    assert .2 <= report["timing"]["command_to_response_s"] <= .8
    assert report["engaged_s"] == pytest.approx(run.t[-1], rel=.02)
    both = median_report([report, report])
    assert both["segments.medium.offset_rms_m"] == flatten(report)["segments.medium.offset_rms_m"]
