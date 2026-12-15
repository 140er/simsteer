"""Closed-loop lateral simulator: a road, a truck, a stand-in model and the
real `LateralController` + `SteeringExecutor`.

It exists to tune and regression-test steering without a rig. Nothing in
here is fitted to a recorded drive yet; every plant and perception number
is a stated assumption that `tools/curve_report.py` can check against a
real `--log-jsonl` run.

Frame: x forward, y left, yaw and curvature positive to the left. The
truck's state is Frenet: distance `s` along the lane centre, lateral
offset `e` (positive left of centre) and heading error `psi`.

    road      piecewise-constant curvature joined by clothoids, with a
              speed profile bounded by lateral acceleration
    plant     command -> transport delay -> input smoothing -> rack
              (axis = (a + b*v^2) * wheel) -> understeer -> yaw lag
    model     every model frame, from a state `latency_s` old, a plan that
              follows the road and returns to the lane centre like a
              damped spring; optionally reading speed low
              (`speed_ratio`) or the lateral world compressed
              (`lateral_scale`), plus slow and per-frame noise

The stand-in model replans from where the truck is, so a controller that
under-steers shows up as a standing offset in curves, as on a real drive.
"""

from __future__ import annotations

import io
import math
from collections import deque
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from simsteer.core.constants import IDX_N, NUM_LANE_LINES, PLAN_WIDTH, T_IDXS
from simsteer.core.control import ControllerConfig, LateralController
from simsteer.core.learners.anticipation import AnticipationLearner
from simsteer.core.learners.curvegain import CurveGainLearner
from simsteer.core.learners.liveparams import LiveParams, TRUSTED_MIN_SAMPLES
from simsteer.core.steering import SteeringExecutor, SteeringTarget

T = np.asarray(T_IDXS, dtype=np.float64)
TICK_S = 0.01
KINDS = ("straight", "sweeping", "medium", "tight")


@dataclass(frozen=True)
class Segment:
    kind: str
    length_m: float
    curvature: float = 0.0      # 1/m, positive left


# Straights between a motorway sweeper, two A-road bends and a tight
# junction-style bend, left and right.
ROUTE = (
    Segment("straight", 500.),
    Segment("sweeping", 400., 1 / 800.),
    Segment("straight", 400.),
    Segment("medium", 300., -1 / 250.),
    Segment("straight", 400.),
    Segment("tight", 140., 1 / 80.),
    Segment("straight", 400.),
    Segment("sweeping", 400., -1 / 600.),
    Segment("straight", 300.),
    Segment("medium", 250., 1 / 180.),
    Segment("straight", 400.),
    Segment("tight", 120., -1 / 70.),
    Segment("straight", 500.),
)


class Road:
    """Curvature, heading and target speed sampled every metre."""

    def __init__(self, route=ROUTE, *, transition_m: float = 40., cruise_mps: float = 22.,
                 lat_accel_mps2: float = 2.0, accel_mps2: float = 0.8,
                 decel_mps2: float = 1.5) -> None:
        self.route = tuple(route)
        ends = np.cumsum([seg.length_m for seg in self.route])
        self.length = float(ends[-1])
        self.s = np.arange(0., self.length + 1.)
        index = np.minimum(np.searchsorted(ends, self.s, side="right"), len(self.route) - 1)
        step = np.array([seg.curvature for seg in self.route])[index]
        # A moving average of the step profile is a linear (clothoid) ramp
        # centred on each joint.
        width = max(1, int(transition_m))
        self.k = np.convolve(np.pad(step, width, mode="edge"),
                             np.ones(width) / width, mode="same")[width:-width]
        self.theta = np.concatenate(([0.], np.cumsum((self.k[1:] + self.k[:-1]) / 2.)))
        # A sample belongs to a curve while the road is still bending for it.
        kinds = np.array([KINDS.index(seg.kind) for seg in self.route])[index]
        bending = np.abs(self.k) > 2e-4
        nearest = kinds.copy()
        for shift in range(1, width + 1):
            for rolled in (np.roll(kinds, shift), np.roll(kinds, -shift)):
                nearest = np.where((nearest == 0) & bending & (rolled != 0), rolled, nearest)
        self.kind = np.where(bending, nearest, 0)
        v = np.minimum(cruise_mps, np.sqrt(lat_accel_mps2 / np.maximum(np.abs(self.k), 1e-9)))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * decel_mps2))
        for i in range(1, len(v)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * accel_mps2))
        self.v = v

    def curvature(self, s):
        return np.interp(s, self.s, self.k)

    def heading(self, s):
        return np.interp(s, self.s, self.theta)

    def speed(self, s) -> float:
        return float(np.interp(s, self.s, self.v))

    def kind_at(self, s) -> int:
        return int(self.kind[min(len(self.kind) - 1, max(0, int(round(s))))])


@dataclass
class Plant:
    """What the game does with the command.

    The defaults are the ETS2 gamepad profile: a rack that needs more
    axis per radian at speed, behind the game's input smoothing. For the
    vJoy wheel use `Plant.wheel()`."""
    wheelbase_m: float = 4.0
    rack_a: float = 3.5
    rack_b: float = 0.0015
    transport_s: float = 0.05
    input_lag_s: float = 0.20
    yaw_lag_s: float = 0.20
    understeer: float = 0.0     # s^2/m^2: curvature = tan(wheel) / (L * (1 + K*v^2))

    @classmethod
    def wheel(cls, **kwargs) -> "Plant":
        return cls(**{"rack_a": 1.41, "rack_b": 0., "input_lag_s": 0.05, **kwargs})


@dataclass
class Perception:
    """How the stand-in model sees the road."""
    hz: float = 20.
    latency_s: float = 0.07
    # Model speed over true speed. The plan is laid out over the distance
    # the model believes it covers, so its yaw per second reads low.
    speed_ratio: float = 1.0
    # Lateral compression of the model's world: offsets, heading error
    # and curvature all read this much of the truth.
    lateral_scale: float = 1.0
    lane_width_m: float = 3.75
    # The plan's return to centre: natural frequency (rad/s) and damping.
    omega: float = 0.9
    zeta: float = 0.9
    # Slow wander of the perceived offset and heading, and per-frame
    # heading jitter.
    offset_noise_m: float = 0.05
    offset_noise_tau_s: float = 1.0
    heading_noise_rad: float = 0.002
    heading_noise_tau_s: float = 0.3
    heading_jitter_rad: float = 0.001
    yaw_rate_noise_rad_s: float = 0.002


@dataclass
class Fit:
    """What SimSteer believes about the rack and the truck."""
    rack_a: float = 3.5
    rack_b: float = 0.0015
    wheelbase_m: float = 4.0


@dataclass
class Samples:
    """100 Hz log of one run; arrays share an index."""
    t: np.ndarray
    s: np.ndarray               # m along the road
    kind: np.ndarray            # index into KINDS
    speed: np.ndarray
    offset: np.ndarray          # m, positive left of centre
    road_k: np.ndarray
    driven_k: np.ndarray
    commanded_k: np.ndarray     # the controller's curvature request
    axis: np.ndarray
    wheel: np.ndarray
    extras: dict = field(default_factory=dict)


def trusted_live_params(fit: Fit) -> LiveParams:
    with redirect_stdout(io.StringIO()):     # the cold-start notice
        lp = LiveParams(seeds={"gamepad": (fit.rack_a, fit.rack_b, 0.)},
                        device_kind="gamepad", clock=lambda: 1e6)
    lp.x[:] = fit.rack_a, fit.rack_b, 0.
    lp.samples = TRUSTED_MIN_SAMPLES
    lp.coverage = {"4": [25, 25], "8": [25, 25]}
    return lp


class StandInModel:
    """Plans from the truck's delayed pose; see the module docstring."""

    def __init__(self, road: Road, perception: Perception, rng: np.random.Generator) -> None:
        self.road, self.p, self.rng = road, perception, rng
        self.offset_noise = self.heading_noise = 0.

    def _wander(self, value: float, sigma: float, tau: float, dt: float) -> float:
        if sigma <= 0:
            return 0.
        keep = math.exp(-dt / tau)
        return keep * value + sigma * math.sqrt(1 - keep * keep) * self.rng.standard_normal()

    def decode(self, s: float, offset: float, psi: float, speed: float):
        p, dt = self.p, 1. / self.p.hz
        self.offset_noise = self._wander(self.offset_noise, p.offset_noise_m,
                                         p.offset_noise_tau_s, dt)
        self.heading_noise = self._wander(self.heading_noise, p.heading_noise_rad,
                                          p.heading_noise_tau_s, dt)
        e0 = p.lateral_scale * offset + self.offset_noise
        psi0 = (p.lateral_scale * psi + self.heading_noise
                + p.heading_jitter_rad * self.rng.standard_normal())
        vm = max(1., p.speed_ratio * speed)
        # e'' + 2*zeta*omega*e' + omega^2*e = 0 from (e0, vm*psi0).
        wd = p.omega * math.sqrt(max(1e-6, 1 - p.zeta ** 2))
        decay = np.exp(-p.zeta * p.omega * T)
        c1, c2 = e0, (vm * psi0 + p.zeta * p.omega * e0) / wd
        cos, sin = np.cos(wd * T), np.sin(wd * T)
        e = decay * (c1 * cos + c2 * sin)
        de = decay * ((c2 * wd - p.zeta * p.omega * c1) * cos
                      - (c1 * wd + p.zeta * p.omega * c2) * sin)
        dde = -2 * p.zeta * p.omega * de - p.omega ** 2 * e
        ahead = s + vm * T
        plan = np.zeros((IDX_N, PLAN_WIDTH), dtype=np.float32)
        yaw = (p.lateral_scale * (self.road.heading(ahead) - self.road.heading(s))
               + (de - de[0]) / vm)
        plan[:, 0] = vm * T
        plan[:, 1] = np.concatenate(([0.], np.cumsum(
            vm * np.diff(T) * np.sin((yaw[1:] + yaw[:-1]) / 2))))
        plan[:, 3] = vm
        plan[:, 11] = yaw
        plan[:, 14] = vm * p.lateral_scale * self.road.curvature(ahead) + dde / vm
        lanes = np.zeros((NUM_LANE_LINES, IDX_N, 2), dtype=np.float32)
        half = p.lateral_scale * p.lane_width_m / 2
        for line, y in enumerate((-e0 + 3 * half, -e0 + half, -e0 - half, -e0 - 3 * half)):
            lanes[line, :, 0] = y
        return SimpleNamespace(plan=plan, desire_state=np.zeros(8), lane_lines=lanes,
                               lane_lines_prob=np.ones(NUM_LANE_LINES))


def live_learners(cfg):
    """The learners the live loop runs beside the controller, as an
    `on_frame` hook: always engaged, never overridden."""
    anticipation, curve_gain = AnticipationLearner(cfg), CurveGainLearner(cfg)

    def on_frame(ctrl, decoded, speed, yaw_rate, dt):
        lane_change = ctrl.last_in_lane_change
        curve_gain.update(dt=dt, decoded=decoded, speed=speed, engaged=True,
                          lane_change=lane_change,
                          saturated=abs(ctrl.last_axis) >= 0.85 * cfg.steer_max)
        anticipation.update(dt=dt, commanded_k=ctrl.last_curvature, yaw_rate=yaw_rate,
                            speed=speed, engaged=True, lane_change=lane_change)
    return on_frame


def simulate(*, controller: ControllerConfig | None = None, plant: Plant | None = None,
             perception: Perception | None = None, fit: Fit | None = None,
             road: Road | None = None, seed: int = 0, duration_s: float | None = None,
             lateral_controller=None, on_frame=None) -> Samples:
    """Drive `road` once and return the log.

    `lateral_controller` replaces the controller class, e.g. with one
    loaded from another revision; it gets `(config, live_params)`.
    `on_frame(ctrl, decoded, speed, yaw_rate, dt)` runs after each control
    frame, for learners the live loop runs beside the controller."""
    road = road or Road()
    plant = plant or Plant()
    perception = perception or Perception()
    fit = fit or Fit()
    cfg = controller or ControllerConfig()
    cfg.wheelbase_m = fit.wheelbase_m
    live_params = trusted_live_params(fit)
    ctrl = (lateral_controller or LateralController)(cfg, live_params)
    executor = SteeringExecutor()
    rng = np.random.default_rng(seed)
    model = StandInModel(road, perception, rng)

    s, offset, psi = 0., 0., 0.
    speed = road.speed(0.)
    axis_filtered = wheel = driven_k = 0.
    transport = deque([0.] * max(1, round(plant.transport_s / TICK_S)))
    poses = deque([(s, offset, psi, speed)] * (1 + round(perception.latency_s / TICK_S)))
    frame_ticks = max(1, round(1. / perception.hz / TICK_S))
    frame_dt = frame_ticks * TICK_S
    rows = []
    tick = 0
    while s < road.length - 1. and (duration_s is None or tick * TICK_S < duration_s):
        now = tick * TICK_S
        if tick % frame_ticks == 0:
            decoded = model.decode(*poses[0])
            yaw_rate = speed * driven_k + perception.yaw_rate_noise_rad_s * rng.standard_normal()
            command = ctrl.compute(decoded, speed, actual_wheel_angle=wheel, dt=frame_dt,
                                   actual_yaw_rate=yaw_rate)
            if on_frame is not None:
                on_frame(ctrl, decoded, speed, yaw_rate, frame_dt)
            rack_bias = live_params.axis_for_wheel_angle(0., speed)
            rack_gain = live_params.axis_for_wheel_angle(1., speed) - rack_bias
            executor.submit(SteeringTarget(command, speed, rack_gain, rack_bias,
                                           cfg.wheelbase_m, cfg.lat_jerk_max_mps3), now)
        axis = executor.tick(now)
        if axis is None:
            raise RuntimeError("steering executor stopped")
        transport.append(axis)
        axis_filtered += -math.expm1(-TICK_S / max(plant.input_lag_s, 1e-3)) * (
            transport.popleft() - axis_filtered)
        wheel = axis_filtered / (plant.rack_a + plant.rack_b * speed * speed)
        target_k = math.tan(wheel) / (plant.wheelbase_m * (1 + plant.understeer * speed * speed))
        driven_k += -math.expm1(-TICK_S / max(plant.yaw_lag_s, 1e-3)) * (target_k - driven_k)

        road_k = float(road.curvature(s))
        ds = speed * math.cos(psi) / (1 - road_k * offset) * TICK_S
        offset += speed * math.sin(psi) * TICK_S
        psi += speed * driven_k * TICK_S - road_k * ds
        s += ds
        speed += max(-1.5 * TICK_S, min(0.8 * TICK_S, road.speed(s) - speed))
        poses.append((s, offset, psi, speed))
        poses.popleft()
        rows.append((now, s, road.kind_at(s), speed, offset, road_k, driven_k,
                     ctrl.last_curvature, axis, wheel))
        tick += 1
    columns = np.asarray(rows).T
    return Samples(columns[0], columns[1], columns[2].astype(int), *columns[3:],
                   extras={"controller": ctrl})
