"""The driving loop: capture -> warp -> model -> control -> device, with
the full overlay/HUD and the live tuning controls.

This is the game-agnostic heart of SimSteer. It owns the per-frame
pipeline, the engagement state machine, the model/capture overlay views,
the HUD, and the keyboard controls. The game-specific bits (telemetry,
wheelbase) come in through a `GameProfile`; the driving math lives in
`core/`. Capture, the model, and the output device are constructed once
and persist for the session.

Two things this loop fixes vs a naive port of v1's monolith:

  - **Overlay alignment.** The default view draws the model's predicted
    path onto the *warped model view* (`model_view_calib`), where the
    image and the model output share one calibrated frame, so the path
    lines up by construction. Drawing onto the raw capture (press `v`)
    depends on the static FOV/pitch being exactly right, which is the
    historical "path too small / not lined up" failure.
  - **Calibration.** `CalibFlow` walks FOV, Camera, Steering and a
    scored Check per game and device, and gates engagement until the
    camera is calibrated. See `simsteer/calib/flow.py`.
"""

from __future__ import annotations

import logging
import math
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, replace

import cv2
import numpy as np

from simsteer.app import audio
from simsteer.app.global_keys import (
    GlobalKeys, KEY_END, KEY_INSERT, KEY_NUMPAD4, KEY_NUMPAD6,
    KEY_PAGEDOWN, KEY_PAGEUP,
)
from simsteer.app.hotkeys import hk_enabled as _hk_enabled
from simsteer.app.manual import ManualInputs
from simsteer.app.nav import ManeuverDir, NavManager, RouteNavigator, lanes_beside
from simsteer.app.probe import SteeringProbe
from simsteer.app.settings import Settings
from simsteer.calib.flow import CalibFlow, Obs, Step, steering_fit_for
from simsteer.calib.fov_source import profile_reader
from simsteer.calib.score import CheckPolicy
from simsteer.core.calibration import Calibration, model_view_calib
from simsteer.core.constants import DESIRE_LEN, T_IDXS
from simsteer.core.finite import NonFiniteError, require_finite
from simsteer.core.control import (
    ControllerConfig, LateralController, LongitudinalController, effective_anticipation,
)
from simsteer.core.learners.anticipation import AnticipationLearner
from simsteer.core.learners.curvegain import CurveGainLearner
from simsteer.core.learners.livecalib import CalStatus, CameraBlockedReason, LiveCalib
from simsteer.core.learners.liveparams import LiveParams
from simsteer.core.lane_change import ManualLaneChange
from simsteer.core.model import DrivingModel
from simsteer.core.postprocess import decode
from simsteer.core.steering import STEERING_TIMEOUT_S, SteeringTarget
from simsteer.core.preprocess import FrameQueue, model_views, sampling_warning, yuv6_to_bgr
from simsteer.games.base import GameProfile, get_profile
from simsteer.paths import data_dir
from simsteer.state import flush_state, take_state_warnings, with_background_saves
from simsteer.state_import import import_legacy_state
from simsteer.runtime.capture import Capture, CaptureConfig
from simsteer.runtime.diagnostics import RunDiagnostics, SLOW_MODEL_BANNER
from simsteer.runtime.fov import FovSolver, model_vision
from simsteer.runtime.faults import neutral_decoded
from simsteer.runtime.output.base import DeviceManager
from simsteer.runtime.output.steering import SteeringOutput
from simsteer.runtime.replay import LiveClock
from simsteer.runtime.telemetry import Telemetry, vehicle_context
from simsteer.runtime.speedscale import SpeedScale
from simsteer.ui.hud import (
    COL_ACCENT_BLUE, COL_ACCENT_GREEN, COL_ACCENT_RED, HudRenderer, HudState,
)
from simsteer.ui.state import calibration_view, toggle_developer_mode
from simsteer.ui.overlay import (
    WINDOW_NAME, draw_developer_panel, draw_overlay,
    handle_calibration_key, setup_window, show_scaled,
)
from simsteer.ui.tuner import Tuner

try:
    from simsteer.version import __version__
except Exception:  # pragma: no cover - version file optional
    __version__ = "0.2.0"

# Desire one-hot indices (openpilot's order). Pulse one into
# model.step(desire=...) and the model's 5 s context buffer holds the
# rising edge, which drives its lane-change planning.
DESIRE_LANE_CHANGE_LEFT = 3
DESIRE_LANE_CHANGE_RIGHT = 4

KEY_BACKSPACE = 8


def certified_controller(cfg) -> dict:
    """The controller snapshot a steering Check records. `contexts_match`
    ignores the exempt fields (calib.flow.CHECK_EXEMPT_CONTROLLER_KEYS)."""
    return {k: v for k, v in asdict(cfg).items() if k != "speed_scale_max"}


MIN_HEALTHY_FPS = 8.0
# Healthy run time (s) before the capture-detail advisory may show.
SAMPLING_NOTICE_HEALTHY_S = 0.5
DISENGAGED_RECENTER_EVERY_N = 20
# DirectML compiles its kernels on the first few inferences (<5 fps);
# don't enforce the fps auto-disengage until past this many frames.
WARMUP_FRAMES = 20
# Until the frame queue holds distinct frames the model sees no motion.
FRAME_QUEUE_FILL = 5
# Telemetry detection is a one-shot handshake; retry this often (frames)
# while unavailable so it recovers without a restart.
TELEMETRY_RETRY_EVERY_N = 40

# Per-key hotkey-id lookups for the calib-tweak keys (gate against the
# disabled-hotkeys registry before calling the overlay handler).
CALIB_KEY_HOTKEY_IDS: dict[int, str] = {
    ord("["): "fov_minus", ord("]"): "fov_plus",
    ord(","): "pitch_minus", ord("."): "pitch_plus",
    ord(";"): "height_minus", ord("'"): "height_plus",
    ord("c"): "save_calib", ord("m"): "mirror_sign",
    ord("0"): "reset_calib_defaults",
}


class WindowKeys:
    """Keys from the overlay window, plus global keys when given."""

    def __init__(self, global_keys: GlobalKeys | None = None) -> None:
        self.global_keys = global_keys

    def poll(self) -> list[int]:
        pressed: list[int] = []
        cv_key = cv2.waitKey(1) & 0xFF
        if cv_key != 0xFF:
            pressed.append(cv_key)
        if self.global_keys is not None:
            pressed.extend(self.global_keys.poll())
        return pressed


class NoKeys:
    def poll(self) -> list[int]:
        return []


def _setup_window_or_exit(w: int, h: int) -> None:
    try:
        setup_window(w, h)
    except cv2.error as e:
        raise SystemExit(
            "this OpenCV build cannot open a window (opencv-python-headless?). "
            f"Run with --headless or install opencv-python. ({e.err})") from None


@with_background_saves
def run(settings: Settings, game: GameProfile | str, *,
        source=None,
        make_telemetry: Callable[[], Telemetry] | None = None,
        clock=None,
        keys=None,
        model=None,
        headless: bool = False,
        max_frames: int | None = None,
        log_path: str | None = None,
        log_timing: bool = False,
        ffb_cap: float | None = None) -> int:
    """Run the driving loop for one pinned game until the user quits (q),
    the source runs out, or `max_frames` frames are done.

    Defaults are the live game: screen capture, the profile's telemetry,
    the wall clock, window plus global keys, and the ONNX model. Replay
    passes a `ReplaySource`, `ReplayTelemetry` and `ReplayClock` instead.
    `headless` opens no window, no tuner and reads no keys.

    Pinned-game only for now: the live `GameDetector` + `SessionManager`
    hot-swap arrives in Phase 2. Per-game state is loaded from the
    per-user data directory and validated before use."""
    profile = get_profile(game) if isinstance(game, str) else game
    if profile is None:
        print(f"unknown game: {game!r}")
        return 2
    game_id = profile.id
    import_legacy_state()
    state_root = data_dir()
    if source is None:
        source = Capture(CaptureConfig(target_fps=20,
                                       window_processes=tuple(profile.process_names)))
    if make_telemetry is None:
        make_telemetry = profile.make_telemetry
    if clock is None:
        clock = LiveClock()

    # --- Per-game state (keyed by game/device, shared with v1) ---
    calib = Calibration.load(game_id, fov_h_deg=profile.camera.fov_h_deg)
    ctrl_cfg = ControllerConfig.load(game_id, seed=profile.controller)
    live_params = LiveParams(game=game_id, device_kind=settings.device,
                             seeds=profile.liveparams.seeds,
                             gates=profile.liveparams.gates,
                             lags=profile.liveparams.lags,
                             clock=clock.now)
    lat_ctrl = LateralController(ctrl_cfg, live_params)
    anticipation = AnticipationLearner(ctrl_cfg)
    last_lead_report = math.nan
    curve_gain = CurveGainLearner(ctrl_cfg)
    saved_curve_gain = ctrl_cfg.learned_curve_gain
    long_ctrl = LongitudinalController(ctrl_cfg)
    speed_scale = SpeedScale(game_id, ctrl_cfg)
    live_calib = LiveCalib(game=game_id, clock=clock.now)

    # --- Session-wide, game-agnostic resources ---
    fq = FrameQueue()
    if model is None:
        model = DrivingModel()
    tel = make_telemetry()
    manual = ManualInputs()
    nav = NavManager()
    route_nav = RouteNavigator()
    lanes_seen = (False, False)
    route_source = None
    if settings.navigate and game_id in ("ets2", "ats") and isinstance(clock, LiveClock):
        from simsteer.runtime.telemetry.ets2_route import Ets2Route
        route_source = Ets2Route()
        route_source.start()
    probe = SteeringProbe(enabled=not settings.no_probe)
    hud_renderer = HudRenderer()

    def passive_fit_allowed() -> bool:
        return profile.capabilities.passive_fit_safe or settings.passive_fit

    pad: DeviceManager | None = None
    if not settings.no_gamepad:
        pad = DeviceManager(initial_kind=settings.device,
                            vjoy_device_id=settings.vjoy_device)
        if pad.kind is None:
            print(f"device init failed: {pad.last_error} — overlay-only")
    ffb = None
    if ffb_cap is not None and pad is not None and pad.kind == "wheel":
        from simsteer.runtime.ffb.passthrough import FfbPassthrough
        ffb = FfbPassthrough(ffb_cap, vjoy_device=settings.vjoy_device)
        if not ffb.start():
            ffb = None
    elif ffb_cap is not None:
        print("FFB disabled: force feedback pass-through needs the vJoy wheel output")

    vision = model_vision(model)
    flow = CalibFlow(
        game_id, settings.device, live_calib=live_calib,
        live_params=live_params, calib=calib,
        steering_fit=steering_fit_for(profile),
        passive_fit=passive_fit_allowed(),
        check_policy=CheckPolicy.for_capabilities(
            steering_fit_for(profile), profile.capabilities.synth_wheel_angle),
        model_identity=getattr(model, "certification_identity", None),
        certification_context=lambda: {
            "controller": certified_controller(ctrl_cfg), "device": settings.device,
            "device_id": settings.vjoy_device,
            "binding": getattr(pad, "binding_identity", None),
            **vehicle_context(tel),
            "capabilities": asdict(profile.capabilities)},
        make_fov_solver=lambda: FovSolver(vision, model_views),
        fov_config=profile_reader(profile.camera.fov_source))

    # Tk owns its windows; publish presentation snapshots from this loop.
    tuner = None
    if not settings.no_tuner and not headless:
        try:
            tuner = Tuner(calib, ctrl_cfg, manual, live_params=live_params,
                  game=game_id, device=pad, settings=settings, probe=probe,
                  live_calib=live_calib, calib_flow=flow)
            print("tuner: slider window opened (set no_tuner to skip)")
        except Exception as e:
            print(f"tuner: failed to open ({e}) — continuing without it")

    print(f"vision: {getattr(model, 'active_provider', '?')}   "
          f"policy: {getattr(model, 'policy_provider', '?')}")
    print(f"game: {profile.display_name}   telemetry: "
          f"{'available' if tel.available else 'NOT detected'}")
    print(f"calibration: {flow.step.value}  camera {live_calib.status_label}  "
          f"(FOV={calib.fov_h_deg:.1f} pitch={calib.pitch_deg:+.1f} "
          f"h={calib.height_m:.2f})")
    print(f"hud: {settings.hud_mode!r} (H toggles)   "
          f"probe: {'on' if probe.enabled else 'off'}")
    print("keys: INSERT engage (accepts a measured FOV)  BACKSPACE keep FOV  "
          "v model/capture  i input  h hud  r recalibrate  "
          "k/l turn-in later/earlier  NumPad4/6 lane L/R  "
          "PgUp/PgDn/End nav  q quit")

    show_input = True
    view_mode = "model"   # default to the self-aligning model view
    last = t_start = clock.now()
    fps = 0.0
    frame_idx = 0
    n_frames = 0
    window_open = False
    log_f = open(log_path, "w", encoding="utf-8") if log_path else None
    diagnostics = RunDiagnostics(state_root, timing_log=log_timing or isinstance(clock, LiveClock))
    blocked_reason = ""
    lane_change = ManualLaneChange()
    banner_text = ""
    banner_color = (200, 200, 200)
    banner_until = 0.0
    sampling_warned = False
    was_engaged_last_frame = False
    last_device_axis: float | None = None
    was_measuring = False
    last_fault = ""
    restart_args = None
    current_fault = ""
    last_stop_banner = float("-inf")
    healthy_since = None
    display_decoded = neutral_decoded()
    last_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    last_control_at = None
    # Capture and inference block this loop. Only the live clock gets a
    # paced writer; replay clocks remain entirely driven by their frames.
    steering_output = None
    if pad is not None and pad.kind is not None and isinstance(clock, LiveClock):
        steering_output = SteeringOutput(
            pad, clock, lambda: (not current_fault and flow.ai_steering_ready
                                and not manual.steer_override
                                and not flow.output_direction.active
                                and live_params.device_kind == flow.device))

    def engage_check() -> tuple[bool, str]:
        if current_fault:
            return False, current_fault
        if not flow.ai_steering_ready:
            return False, flow.engage_block()
        if pad is None or pad.kind is None:
            return False, "no virtual gamepad (install ViGEm)"
        if not tel.available or v_real is None:
            return False, "game telemetry not detected"
        if settings.force_engage:
            return True, ""
        if fps < MIN_HEALTHY_FPS:
            return False, f"frame rate too low ({fps:.1f} < {MIN_HEALTHY_FPS:.0f})"
        why = flow.engage_block()
        if why:
            return False, why
        if live_calib.cal_status != CalStatus.CALIBRATED:
            return False, "camera calibration not done — drive manually first"
        return True, ""

    def set_banner(text: str, color: tuple[int, int, int], secs: float) -> None:
        nonlocal banner_text, banner_color, banner_until
        banner_text = text
        banner_color = color
        banner_until = clock.now() + secs

    def hk(hk_id: str) -> bool:
        return _hk_enabled(hk_id, settings)

    def stop_output(reason: str | NonFiniteError = "", *, user_stop=False,
                    preserve_bind=False) -> None:
        # All loop disengagement paths share this handback hook. A device
        # backend may supply insert_disengage() for explicit driver takeover.
        nonlocal last_fault, last_device_axis, was_measuring
        nonlocal was_engaged_last_frame, last_stop_banner, healthy_since
        nonlocal last_control_at
        was_engaged = bool(pad and (pad.engaged or was_engaged_last_frame))
        if ffb is not None:
            ffb.update(False)  # release the wheel before anything else
        diagnostics.incident(reason, user_stop=user_stop and was_engaged)
        keep_bind = (preserve_bind and pad is not None and not pad.engaged
                     and getattr(pad, "binding_active", False))
        if steering_output is not None:
            steering_output.reset()
        if pad is not None and not keep_bind:
            handback = (getattr(pad, "insert_disengage", pad.disengage)
                        if user_stop and was_engaged else pad.disengage)
            handback()
        if flow.output_direction.active:
            flow.output_direction.cancel("Output stopped")
        lat_ctrl.reset()
        anticipation.reset()
        curve_gain.reset()
        last_control_at = None
        long_ctrl.reset()
        probe.reset()
        lane_change.reset()
        last_device_axis = None
        was_measuring = False
        if was_engaged:
            audio.play("disengage")
            now = clock.now()
            if user_stop or now - last_stop_banner >= .25:
                message = "invalid data" if isinstance(reason, NonFiniteError) else reason
                set_banner("Disengaged" if user_stop else "Stopped: " + message,
                           COL_ACCENT_BLUE, 3.0)
                last_stop_banner = now
        was_engaged_last_frame = False
        source = str(reason)
        if source and source != last_fault:
            logging.getLogger(__name__).warning("Output stopped: %s", source)
        last_fault = source
        healthy_since = None

    def restart_calibration(reason: str) -> None:
        stop_output(reason)
        flow.restart(reason)
        set_banner("CALIBRATION RESET", (80, 220, 255), 4.0)

    with source as cap:
        if keys is None and headless:
            keys = NoKeys()
        elif keys is None:
            watched = {KEY_INSERT, KEY_NUMPAD4, KEY_NUMPAD6,
                       KEY_PAGEUP, KEY_PAGEDOWN, KEY_END}
            keys = WindowKeys(GlobalKeys(watched)
                              if sys.platform == "win32" else None)

        if settings.force_engage and pad is not None and flow.ai_steering_ready:
            pad.engage()
            print("force-engage: pad engaged at startup (DEV — needs "
                  "calibration to actually track)")

        was_engaged_last_frame = bool(pad and pad.engaged)
        try:
            while max_frames is None or n_frames < max_frames:
                diagnostics.begin_tick()
                if tuner is not None:
                    restart_args = tuner.take_restart_request()
                    if restart_args:
                        stop_output("Restarting")
                        break
                frame_idx += 1
                state_notice = take_state_warnings(state_root)
                if state_notice:
                    set_banner(state_notice, COL_ACCENT_RED, 10.0)
                t_grab = time.perf_counter()
                frame = cap.grab()
                t_captured = time.perf_counter()
                fresh_frame = frame is not None
                if not fresh_frame and cap.done:
                    break
                pressed = keys.poll()
                if ord("q") in pressed and hk("quit"):
                    break
                if KEY_INSERT in pressed and pad is not None and pad.engaged:
                    stop_output(user_stop=True)
                    pressed.remove(KEY_INSERT)
                current_fault = "" if fresh_frame else "Capture unavailable"
                if steering_output is not None:
                    current_fault = steering_output.take_fault() or current_fault
                if fresh_frame:
                    last_frame = frame
                    calib.update_for_frame(frame.shape)
                    n_frames += 1
                else:
                    frame = last_frame
                frame_fov_h_deg = float(calib.fov_h_deg)
                frame_camera_pose = {name: getattr(calib, name)
                                     for name in ("pitch_deg", "yaw_deg", "height_m")}
                t_warp = t_model = t_ctrl = time.perf_counter()
                now_perf = clock.now()
                dt = max(1e-3, now_perf - last)
                now_wall = now_perf
                lane_change.expire(now_wall)
                decoded = display_decoded
                vx = None
                nav_desire_idx = None
                ai_steer = steer = ai_throttle = ai_brake = throttle_out = brake_out = 0.
                fov_vision_s = 0.
                camera_learning = False
                camera_rejection = None
                pipeline_healthy = False
                restart_reason = flow.take_restart_request()
                if restart_reason:
                    restart_calibration(restart_reason)
                if live_params.device_kind != flow.device:
                    stop_output("Output device changed")
                    flow.switch_device(live_params.device_kind)
                # Replace placeholder dimensions only on the first real capture.
                if not headless and (not window_open or (fresh_frame and n_frames == 1)):
                    h, w = frame.shape[:2]
                    win_w = min(w, settings.max_width)
                    _setup_window_or_exit(win_w, int(round(h * win_w / w)))
                    cv2.setWindowTitle(WINDOW_NAME, f"SimSteer {__version__} — {profile.display_name}")
                    window_open = True

                # Recover telemetry if it wasn't live at launch.
                if (not tel.available and getattr(tel, "needs_reconnect", True)
                        and frame_idx % TELEMETRY_RETRY_EVERY_N == 0):
                    tel.close()
                    tel = make_telemetry()

                # --- Telemetry reads ---
                v_real = tel.speed_mps()
                v_ego = v_real if v_real is not None else ctrl_cfg.default_speed
                actual_yaw = tel.yaw_rate_rad_s()
                wheel_angle = tel.wheel_angle_rad(ctrl_cfg.wheelbase_m)
                game_steer = tel.game_steer()
                user_steer = getattr(tel, "user_steer", lambda: None)()

                try:
                    require_finite("telemetry", speed=v_real, yaw=actual_yaw,
                                   wheel=wheel_angle, axis=game_steer, user=user_steer)
                    require_finite("manual", **vars(manual))
                    require_finite("calibration", **vars(calib))
                    if not tel.available or v_real is None:
                        current_fault = current_fault or "Telemetry unavailable"
                    if current_fault:
                        stop_output(current_fault, preserve_bind=True)
                    binding = bool(pad and getattr(pad, "tick_bind", lambda *a, **kw: False)(
                        now_perf, v_real if tel.available else None,
                        manual_override=manual.steer_override or manual.long_override))
                    if fresh_frame:
                        # --- Compose desire, then run the model ---
                        img_narrow, img_wide = fq.push(frame, calib)
                        nav_desire_idx = nav.tick(v_ego=v_ego, dt=dt, now_t=now_perf)
                        if hasattr(tel, "nav_distance_m"):
                            nav.update_destination(tel.nav_distance_m(), tel.nav_time_s())
                        if route_source is not None:
                            route_nav.set_route(*route_source.route, route_source.status)
                            driving = bool(pad and pad.engaged and flow.ai_steering_ready
                                           and not manual.steer_override)
                            route_idx = route_nav.tick(
                                getattr(tel, "world_pose", lambda: None)(), v_ego, now_perf,
                                lanes_seen if driving else (False, False),
                                ctrl_cfg.lane_change_hold_s)
                            # A maneuver queued by hand goes before the route.
                            if nav_desire_idx is None:
                                nav_desire_idx = route_idx
                        effective_idx = lane_change.model_desire(nav_desire_idx)
                        if effective_idx is not None:
                            desire_vec = np.zeros(DESIRE_LEN, dtype=np.float32)
                            desire_vec[effective_idx] = 1.0
                        else:
                            desire_vec = None
                        t_model = time.perf_counter()
                        vision_out, policy_out = model.step(img_narrow, img_wide, desire=desire_vec)
                        t_ctrl = time.perf_counter()
                        decoded = decode(vision_out, policy_out)
                        require_finite("decoded", **vars(decoded))
                        # For navigation's next frame: lanes next to ours.
                        lanes_seen = lanes_beside(decoded.lane_lines, decoded.lane_lines_prob)
                        if lane_change.observe(decoded.desire_state,
                                               ctrl_cfg.lane_change_desire_threshold):
                            set_banner("Lane change complete", COL_ACCENT_BLUE, 1.5)
                        vx = (float(decoded.pose[0])
                              if decoded.pose is not None and len(decoded.pose) > 0
                              else None)

                        # --- Calibration: FOV measurement, then camera pose ---
                        fov_vision_s = 0.0
                        if flow.step is Step.FOV and frame_idx > FRAME_QUEUE_FILL:
                            before = flow.fov_solver.vision_s
                            flow.feed_fov(frame, vx, v_real, actual_yaw,
                                          time.perf_counter)
                            fov_vision_s = flow.fov_solver.vision_s - before
                        # Advisory only once the pipeline has run cleanly for a
                        # moment, so startup faults keep the banner to themselves.
                        if (flow.step is not Step.FOV and not sampling_warned
                                and healthy_since is not None
                                and now_perf - healthy_since >= SAMPLING_NOTICE_HEALTHY_S):
                            notice = sampling_warning(frame.shape[1], calib.fov_h_deg)
                            if notice and not current_fault and now_perf >= banner_until:
                                print(notice)
                                set_banner(notice, COL_ACCENT_BLUE, 10.0)
                                sampling_warned = True
                        camera_learning = flow.camera_learning
                        if camera_learning:
                            live_calib.update(
                                calib, decoded.pose, decoded.road_transform,
                                actual_yaw, v_real,
                                pose_std=decoded.pose_std,
                                road_transform_std=decoded.road_transform_std,
                                wide_from_device_euler=decoded.wide_from_device_euler,
                                game_steer=game_steer)
                        camera_rejection = (live_calib.last_rejection_reason
                                            if camera_learning else None)

                        # --- Lateral + longitudinal control ---
                        control_now = clock.now()
                        control_dt = (.05 if last_control_at is None
                                      else control_now - last_control_at)
                        if not 0 < control_dt <= STEERING_TIMEOUT_S:
                            lat_ctrl.reset()
                            probe.reset()
                            control_dt = .05
                        last_control_at = control_now
                        output_fault = flow.observe_output(
                            command=(steering_output.last_axis if steering_output is not None
                                     else last_device_axis),
                            observed=game_steer if tel.available else None,
                            speed=v_real, engaged=bool(pad and pad.engaged),
                            manual_override=manual.steer_override,
                            user_axis=user_steer,
                            lane_change=lane_change.active or lat_ctrl.last_in_lane_change,
                            dt=control_dt)
                        if output_fault and pad is not None:
                            stop_output("Output direction changed")
                            current_fault = "Output direction changed"
                        ai_steer = lat_ctrl.compute(
                            decoded, v_ego, actual_wheel_angle=wheel_angle,
                            lane_change_command_active=lane_change.active, dt=control_dt,
                            wheel_sign=flow.steering_sign,
                            actual_yaw_rate=actual_yaw if tel.available else None,
                            route_curvature=route_nav.steer_curvature,
                            route_weight=route_nav.steer_weight)
                        require_finite("lateral", output=ai_steer)
                        # A driver override steers the truck, not the command.
                        ai_steering = (bool(pad and pad.engaged) and flow.ai_steering_ready
                                       and not manual.steer_override)
                        if curve_gain.update(
                                dt=control_dt, decoded=decoded, speed=v_real, engaged=ai_steering,
                                lane_change=lane_change.active or lat_ctrl.last_in_lane_change,
                                saturated=abs(ai_steer) >= 0.85 * ctrl_cfg.steer_max) and abs(
                                    ctrl_cfg.learned_curve_gain - saved_curve_gain) >= 0.01:
                            saved_curve_gain = ctrl_cfg.learned_curve_gain
                            ctrl_cfg.save(game=game_id)
                            print(f"curve gain {saved_curve_gain:.2f}")
                        if anticipation.update(
                                dt=control_dt, commanded_k=lat_ctrl.last_curvature,
                                yaw_rate=actual_yaw if tel.available else None, speed=v_real,
                                engaged=ai_steering,
                                lane_change=lane_change.active or lat_ctrl.last_in_lane_change):
                            # Queued to the session's background writer.
                            ctrl_cfg.save(game=game_id)
                            lead = ctrl_cfg.lookahead_s + effective_anticipation(ctrl_cfg)
                            if abs(lead - last_lead_report) >= 0.02:
                                last_lead_report = lead
                                print(f"turn-in lead {lead:.2f}s "
                                      f"(measured delay {anticipation.last_delay_s:.2f}s)")
                        ai_steer = flow.device_axis(ai_steer)
                        steer = manual.steer if manual.steer_override else ai_steer
                        if pad is not None and flow.ai_steering_ready and not manual.steer_override:
                            steer += probe.tick(
                                dt=control_dt, ai_axis=steer, v_ego=v_real,
                                in_lane_change=lane_change.active,
                                engaged=pad.engaged,
                                lp_trusted=live_params.trusted(),
                                calibrating=flow.probe_wanted)
                        long_ctrl.speed_scale = speed_scale.update(
                            flow, tel, vx, control_dt, healthy=not current_fault)
                        long_ctrl.route_speed_cap = route_nav.speed_cap
                        ai_throttle, ai_brake = long_ctrl.compute(decoded, v_ego)
                        require_finite("longitudinal", throttle=ai_throttle, brake=ai_brake)
                        if not flow.ai_steering_ready:
                            ai_throttle = ai_brake = 0.0
                        if manual.long_override:
                            throttle_out, brake_out = manual.throttle, manual.brake
                        else:
                            throttle_out, brake_out = ai_throttle, ai_brake

                        # Capture the rack used for this command before learning
                        # changes it. Trim and probe are already part of steer.
                        steering_target = None
                        if (steering_output is not None and pad.engaged
                                and flow.ai_steering_ready and not manual.steer_override):
                            rack_bias = live_params.axis_for_wheel_angle(0., v_ego)
                            rack_gain = live_params.axis_for_wheel_angle(1., v_ego) - rack_bias
                            output_sign = flow.device_axis(1.)
                            steering_target = SteeringTarget(
                                steer, v_ego, output_sign * rack_gain,
                                output_sign * rack_bias, ctrl_cfg.wheelbase_m,
                                ctrl_cfg.lat_jerk_max_mps3)

                        # --- Feed LiveParams (after the command is known) ---
                        # Disengaged, the observed axis is the player's, so only
                        # profiles whose rack response doesn't depend on the input
                        # device fit from it. Replay has no pad and fits here too.
                        engaged_now = bool(pad is not None and pad.engaged)
                        flow.passive_fit = passive_fit_allowed()
                        if (engaged_now and flow.ai_steering_ready) or (not engaged_now and flow.passive_fit):
                            # LiveParams fits game input units, never device units.
                            applied_axis = (steering_output.last_axis
                                            if steering_output is not None and engaged_now
                                            and not manual.steer_override else steer)
                            cmd = (applied_axis * (flow.output_direction.sign if flow.steering_fit else 1)
                                   if engaged_now and applied_axis is not None else game_steer)
                            if not engaged_now or applied_axis is not None:
                                live_params.update(game_steer, v_real, wheel_angle,
                                                   commanded_axis=cmd,
                                                   gate_override=flow.gate_override)

                        live_params.validate_state()
                        live_calib.validate_state()
                        require_finite("command", steering=steer, throttle=throttle_out,
                                       brake=brake_out)
                        diagnostics.control(lat_ctrl, steer - ai_steer if not manual.steer_override else 0.,
                                            long_ctrl.speed_scale)
                        # --- Device output ---
                        last_device_axis = None
                        if pad is not None:
                            measuring = flow.output_direction.active
                            if steering_output is not None and (binding or measuring
                                    or not pad.engaged or manual.steer_override):
                                steering_output.reset()
                            if binding:
                                pass
                            elif current_fault or not tel.available or v_real is None:
                                stop_output(current_fault or "Telemetry unavailable")
                            elif measuring:
                                # Verification is steering only, with AI disengaged.
                                # INSERT explicitly starts it; --no-probe only disables
                                # the later rack-fitting perturbation.
                                steer = flow.measure_output(
                                    speed=v_real if tel.available else None,
                                    observed=game_steer, user_axis=user_steer, dt=control_dt,
                                    manual_override=manual.steer_override or pad.engaged
                                    or lane_change.active)
                                require_finite("output_check", steering=steer)
                                pad.set_steering(steer, force=True)
                                throttle_out = brake_out = 0.0
                                if not flow.output_direction.active:
                                    pad.center()
                                    lat_ctrl.reset()
                            elif was_measuring:
                                pad.center()
                            elif pad.engaged:
                                if steering_target is not None:
                                    steering_output.submit(steering_target, clock.now())
                                else:
                                    pad.set_steering(steer)
                                last_device_axis = steer
                                pad.set_throttle_brake(throttle_out, brake_out)
                            else:
                                if frame_idx % DISENGAGED_RECENTER_EVERY_N == 0:
                                    pad.center()
                                if manual.steer_override:
                                    pad.set_steering(manual.steer, force=True)
                                if manual.long_override:
                                    pad.set_throttle_brake(manual.throttle,
                                                           manual.brake, force=True)
                            was_measuring = flow.output_direction.active

                        pipeline_healthy = True
                except NonFiniteError as exc:
                    stop_output(exc)
                    if flow.camera_learning:
                        live_calib.record_blocked(CameraBlockedReason.NON_FINITE)
                    current_fault = "Invalid data"
                    decoded = display_decoded
                    v_real = actual_yaw = wheel_angle = game_steer = user_steer = None
                    v_ego = ctrl_cfg.default_speed
                    ai_steer = steer = ai_throttle = ai_brake = throttle_out = brake_out = 0.
                    camera_learning = False
                    camera_rejection = "non_finite"

                if not current_fault:
                    healthy_since = now_perf if healthy_since is None else healthy_since
                    if now_perf - healthy_since >= .25:
                        last_fault = ""

                # --- FPS + auto-disengage (with DML-warmup grace) ---
                now = clock.now()
                fps = 1.0 / max(now - last, 1e-3)
                last = now
                if (pad is not None and pad.engaged and fps < MIN_HEALTHY_FPS
                        and frame_idx > WARMUP_FRAMES):
                    stop_output(f"frame rate dropped ({fps:.1f} fps)")
                    current_fault = "Low frame rate"

                engaged_now = bool(pad is not None and pad.engaged)
                if was_engaged_last_frame and not engaged_now:
                    stop_output(user_stop=True)
                was_engaged_last_frame = engaged_now
                if ffb is not None:
                    ffb.update(engaged_now and not current_fault and pad.kind == "wheel")
                direction_was_ready = flow.direction.ready
                if pipeline_healthy:
                    flow.tick(Obs(
                        now=now, dt=dt, v=v_real, yaw_rate=actual_yaw,
                        wheel=wheel_angle, vx_model=vx,
                        observed_axis=game_steer,
                        model_curvature=lat_ctrl.last_curvature,
                        lane_offset=_lane_offset(decoded),
                        axis=float((steering_output.last_axis or 0.)
                                   if steering_output is not None and engaged_now
                                   and not manual.steer_override else steer),
                        driving=engaged_now or pad is None, engaged=engaged_now,
                        lane_change=(lane_change.active
                                     or lat_ctrl.last_in_lane_change),
                        telemetry_ok=tel.available))
                if flow.direction.ready and not direction_was_ready:
                    lat_ctrl.reset()
                if (not flow.ai_steering_ready
                        and pad is not None and pad.engaged):
                    stop_output("Steering calibration required")
                allowed, blocked_reason = engage_check()
                t_render = time.perf_counter()

                # --- Keys (game-focused global + overlay-focused cv2) ---
                # Read before rendering, so headless replay with scripted
                # keys takes the same path as the window.
                quit_loop = False
                for key in pressed:
                    if key == ord("q") and hk("quit"):
                        quit_loop = True
                        break
                    if key == ord("v") and hk("view_toggle"):
                        view_mode = "capture" if view_mode == "model" else "model"
                        print(f"view: {view_mode}")
                    elif key == ord("i") and hk("input_inset"):
                        show_input = not show_input
                    elif key == ord("h") and hk("hud_mode"):
                        toggle_developer_mode(settings)
                        print(f"hud: {settings.hud_mode!r}")
                    elif key == ord("r") and hk("recalibrate"):
                        restart_calibration("R pressed")
                    elif key == KEY_INSERT and current_fault:
                        audio.play("denied")
                        set_banner("CANNOT ENGAGE — " + current_fault, COL_ACCENT_BLUE, 3.0)
                    elif key == KEY_INSERT and flow.accept_fov():
                        set_banner(f"FOV {calib.fov_h_deg:.0f}", COL_ACCENT_GREEN, 3.0)
                    elif key == KEY_BACKSPACE and hk("keep_fov") and flow.keep_fov():
                        set_banner(f"FOV {calib.fov_h_deg:.0f} kept",
                                   COL_ACCENT_BLUE, 3.0)
                    elif key == KEY_INSERT and pad is not None and hk("engage"):
                        if (flow.step is Step.STEERING and flow.direction.ready
                                and not flow.output_direction.ready and not pad.engaged):
                            output = flow.output_direction
                            if output.active:
                                output.cancel("Press INSERT to check steering direction")
                                pad.center()
                            elif pad.kind is not None:
                                output.start(speed=v_real if tel.available else None,
                                             observed=game_steer, user_axis=user_steer,
                                             manual_override=manual.steer_override)
                                pad.center()
                            probe.reset()
                            lat_ctrl.reset()
                        elif pad.engaged:
                            stop_output(user_stop=True)
                        else:
                            flow.confirm_check()
                            ok, why = engage_check()
                            if not ok:
                                audio.play("denied")
                                set_banner(f"CANNOT ENGAGE — {why}",
                                           COL_ACCENT_BLUE, 3.0)
                                print(f"-> ENGAGE BLOCKED: {why}")
                            else:
                                pad.engage()
                                lat_ctrl.reset()
                                audio.play("engage")
                                set_banner("ENGAGED", COL_ACCENT_GREEN, 1.5)
                                print("-> ENGAGED")
                    elif key == KEY_NUMPAD4 and hk("lane_change_left"):
                        lane_change.request(DESIRE_LANE_CHANGE_LEFT, now,
                                            ctrl_cfg.lane_change_hold_s)
                        print("lane change LEFT commanded")
                    elif key == KEY_NUMPAD6 and hk("lane_change_right"):
                        lane_change.request(DESIRE_LANE_CHANGE_RIGHT, now,
                                            ctrl_cfg.lane_change_hold_s)
                        print("lane change RIGHT commanded")
                    elif key == KEY_PAGEUP and hk("nav_queue_left"):
                        nav.queue(ManeuverDir.LEFT)
                        print(f"NAV: queued LEFT (queue {nav.queue_len})")
                    elif key == KEY_PAGEDOWN and hk("nav_queue_right"):
                        nav.queue(ManeuverDir.RIGHT)
                        print(f"NAV: queued RIGHT (queue {nav.queue_len})")
                    elif key == KEY_END and hk("nav_clear"):
                        nav.clear()
                        print("NAV: queue cleared")
                    elif key == ord("k"):
                        ctrl_cfg.curvature_anticipation_s = round(max(
                            -0.4, ctrl_cfg.curvature_anticipation_s - 0.05), 2)
                        print("turn-in LATER: anticipation="
                              f"{ctrl_cfg.curvature_anticipation_s:+.2f}s "
                              f"(lead {ctrl_cfg.lookahead_s + ctrl_cfg.curvature_anticipation_s:.2f}s)")
                    elif key == ord("l"):
                        ctrl_cfg.curvature_anticipation_s = round(min(
                            0.6, ctrl_cfg.curvature_anticipation_s + 0.05), 2)
                        print("turn-in EARLIER: anticipation="
                              f"{ctrl_cfg.curvature_anticipation_s:+.2f}s "
                              f"(lead {ctrl_cfg.lookahead_s + ctrl_cfg.curvature_anticipation_s:.2f}s)")
                    else:
                        calib_hk_id = CALIB_KEY_HOTKEY_IDS.get(key)
                        if calib_hk_id and not hk(calib_hk_id):
                            continue
                        if (calib_hk_id in ("mirror_sign", "reset_calib_defaults")
                                and pad is not None and pad.engaged):
                            print("calibration locked while engaged")
                            continue
                        msg = handle_calibration_key(calib, key)
                        if msg is not None:
                            print(msg)

                diagnostics.observe(
                    t=now - t_start, decoded=decoded, speed=v_real, yaw=actual_yaw,
                    wheel=wheel_angle, observed_axis=game_steer, user_axis=user_steer,
                    final_axis=steer,
                    executor_axis=(steering_output.last_axis if steering_output is not None
                                   else last_device_axis),
                    engaged=engaged_now, manual=manual.steer_override or manual.long_override,
                    intervention=live_params.last_intervened_ts, fresh=fresh_frame and pipeline_healthy,
                    calibration=calib, camera_pose=frame_camera_pose,
                    frame_fov=frame_fov_h_deg,
                    output_sign=flow.output_direction.sign,
                    counters=(t_grab, t_captured, t_warp, t_model, t_ctrl, t_render, fov_vision_s),
                    fault=bool(current_fault))
                if diagnostics.slow and now >= banner_until:
                    set_banner(SLOW_MODEL_BANNER, COL_ACCENT_BLUE, 2.)
                elif not diagnostics.slow and banner_text == SLOW_MODEL_BANNER:
                    banner_until = 0.
                row = None
                if log_f is not None:
                    row = {
                        "frame": n_frames,
                        "t": round(now - t_start, 4),
                        "v_ego": round(float(v_ego), 4),
                        "steer_axis": round(float(steer), 6),
                        "ai_steer_axis": round(float(ai_steer), 6),
                        "curvature": round(float(lat_ctrl.last_curvature), 7),
                        "target_wheel": round(float(lat_ctrl.last_target_wheel), 7),
                        "wheel_angle": wheel_angle,
                        "observed_axis": game_steer,
                        "throttle": round(float(throttle_out), 4),
                        "brake": round(float(brake_out), 4),
                        "engaged": engaged_now,
                        "telemetry": "ok" if tel.available else "lost",
                        "output_fault": current_fault or None,
                        "camera_learning": camera_learning,
                        "camera_rejection": camera_rejection,
                        "camera_sample": ({
                            **{name: (getattr(decoded, name).tolist()
                                      if getattr(decoded, name) is not None else None)
                               for name in ("pose", "road_transform", "pose_std",
                                            "road_transform_std", "wide_from_device_euler")},
                            "actual_yaw_rate": actual_yaw, "v_ego": v_real,
                            "game_steer": game_steer,
                            "calibration": frame_camera_pose,
                        } if camera_learning else None),
                        "actual_speed_mps": v_real,
                        "actual_yaw_rad_s": actual_yaw,
                        "pose_vx": vx,
                        "pose_lateral_std": (float(decoded.pose_std[1])
                                             if decoded.pose_std is not None
                                             and len(decoded.pose_std) >= 2 else None),
                        "road_height_m": (float(decoded.road_transform[2])
                                          if decoded.road_transform is not None
                                          and len(decoded.road_transform) >= 3 else None),
                        "road_height_std_m": (float(decoded.road_transform_std[2])
                                              if decoded.road_transform_std is not None
                                              and len(decoded.road_transform_std) >= 3 else None),
                        "fov_h_deg": frame_fov_h_deg,
                        "frame_width": calib.image_w,
                        "frame_height": calib.image_h,
                        **flow.log_fields(),
                    }
                    if route_source is not None:
                        pos, man = route_nav.position, route_nav.maneuver
                        row["nav"] = {
                            "status": route_nav.source_status,
                            "s": pos and round(pos.s, 1),
                            "lateral": pos and round(pos.lateral, 2),
                            "maneuver": man and man.label(),
                            "distance": man and round(route_nav.distance_m, 1),
                            "speed_cap": (round(route_nav.speed_cap, 2)
                                          if math.isfinite(route_nav.speed_cap) else None),
                            "desire": nav_desire_idx,
                            "lane_changes": route_nav.lane_changes,
                            "lanes": list(lanes_seen),
                            "lane_y": [round(float(v), 2) for v in
                                       decoded.lane_lines[:, 4:12, 0].mean(axis=1)],
                            "lane_prob": [round(float(v), 2) for v in decoded.lane_lines_prob],
                            "edge_y": [round(float(v), 2) for v in
                                       decoded.road_edges[:, 4:12, 0].mean(axis=1)],
                            "steer_weight": round(route_nav.steer_weight, 3),
                            "steer_curvature": round(route_nav.steer_curvature, 5),
                        }
                    if log_timing:
                        # The FOV step's extra vision runs are model time.
                        row.update(
                            cap_ms=round((t_warp - t_grab) * 1e3, 3),
                            warp_ms=round((t_model - t_warp) * 1e3, 3),
                            model_ms=round((t_ctrl - t_model + fov_vision_s) * 1e3, 3),
                            ctrl_ms=round((t_render - t_ctrl - fov_vision_s) * 1e3, 3),
                            frame_ms=round((t_render - t_grab) * 1e3, 3))

                if quit_loop:
                    diagnostics.finish(time.perf_counter(), row, log_f)
                    break
                if headless:
                    diagnostics.finish(time.perf_counter(), row, log_f)
                    continue

                # --- Render: model view (self-aligning) or capture view ---
                # BOTH views project the model's path using the height the
                # MODEL assumes (road_transform[2], ~1.2 m), NOT our physical
                # cab height. comma's model predicts road geometry at its
                # trained height; projecting with the taller calib.height_m
                # (~2.1 m, what LiveCalib estimates for the real mount) pushes
                # the near path off the bottom of the frame and squishes the
                # rest toward the horizon — the "path too small / converging
                # low" bug. Fall back to LiveCalib's estimate, then calib.
                rt = decoded.road_transform
                model_h = (float(rt[2]) if rt is not None and len(rt) >= 3
                           and 0.5 < float(rt[2]) < 4.0
                           else (live_calib.height_estimate or calib.height_m))
                if view_mode == "model" and fq.last_yuv is not None:
                    mv_bgr = yuv6_to_bgr(fq.last_yuv)
                    mv_h = 720
                    mv_w = mv_h * mv_bgr.shape[1] // mv_bgr.shape[0]
                    mv_bgr = cv2.resize(mv_bgr, (mv_w, mv_h),
                                        interpolation=cv2.INTER_LINEAR)
                    mv_calib = model_view_calib(
                        calib,
                        captured_shape=fq.last_captured_shape or frame.shape,
                        cropped_shape=fq.last_cropped_shape or frame.shape,
                        view_w=mv_w, view_h=mv_h, model_height_m=model_h)
                    overlay = draw_overlay(mv_bgr, decoded, mv_calib,
                                           engaged=engaged_now, mode=settings.hud_mode)
                else:
                    cap_calib = replace(calib, height_m=model_h)
                    overlay = draw_overlay(frame, decoded, cap_calib,
                                           engaged=engaged_now, mode=settings.hud_mode)

                # --- HUD ---
                hud_state = _build_hud_state(
                    pad=pad, view_mode=view_mode, fps=fps, v_real=v_real,
                    v_ego=v_ego, settings=settings, banner_text=banner_text,
                    banner_color=banner_color, banner_until=banner_until,
                    blocked_reason=blocked_reason, lane_change_idx=lane_change.index,
                    lane_change_active=lane_change.active, manual=manual,
                    probe=probe, lat_ctrl=lat_ctrl, long_ctrl=long_ctrl,
                    live_params=live_params, live_calib=live_calib,
                    ctrl_cfg=ctrl_cfg, flow=flow,
                    decoded=decoded, actual_yaw=actual_yaw, wheel_angle=wheel_angle,
                    game_steer=game_steer, steer=steer, ai_steer=ai_steer,
                    ai_throttle=ai_throttle, ai_brake=ai_brake,
                    throttle_out=throttle_out, brake_out=brake_out, nav=nav, route_nav=route_nav,
                    now=now)
                if diagnostics.hud_text:
                    hud_state.dev_lines.append((diagnostics.hud_text, (200, 200, 255)))
                hud_renderer.draw(overlay, hud_state, mode=settings.hud_mode)
                if settings.hud_mode == "dev":
                    draw_developer_panel(
                        overlay, decoded, calib, hud_state,
                        fq.last_yuv_narrow if show_input else None,
                        fq.last_yuv_wide if show_input else None)
                if tuner is not None:
                    tuner.update_state(hud_state)
                show_scaled(overlay, settings.max_width)
                diagnostics.finish(time.perf_counter(), row, log_f)

        finally:
            if ffb is not None:
                ffb.close()
            if steering_output is not None:
                steering_output.close()
            if pad is not None:
                stop_output(user_stop=True)
                getattr(pad, "shutdown_output", pad.disengage)()
            diagnostics.close()
            speed_scale.save()
            live_params.save()
            live_calib.save_state(game_id)
            calib.save(game=game_id)
            flow.save()
            tel.close()
            if route_source is not None:
                route_source.close()
            if log_f is not None:
                log_f.close()
            if window_open:
                cv2.destroyAllWindows()
    # Output is neutral and capture is closed. A replacement process must
    # observe the final snapshots before it starts loading its own state.
    flush_state()
    if restart_args:
        try:
            subprocess.Popen(restart_args)
        except OSError as exc:
            logging.getLogger(__name__).error("Restart failed: %s", exc)
            return 1
    print(f"frames: {n_frames}")
    return 0


def _build_hud_state(*, pad, view_mode, fps, v_real, v_ego, settings,
                     banner_text, banner_color, banner_until, blocked_reason,
                     lane_change_idx, lane_change_active, manual, probe,
                     lat_ctrl, long_ctrl, live_params, live_calib, ctrl_cfg,
                     flow, decoded, actual_yaw, wheel_angle, game_steer,
                     steer, ai_steer, ai_throttle, ai_brake, throttle_out,
                     brake_out, nav, route_nav, now) -> HudState:
    """Assemble both the clean user-mode HudState fields and the dev-mode
    text stack. Kept out of the hot loop body for readability."""
    if pad is None:
        eng_label, eng_col = "NO GAMEPAD", COL_ACCENT_RED
    elif pad.engaged:
        eng_label, eng_col = "ENGAGED", COL_ACCENT_GREEN
    else:
        eng_label, eng_col = "DISENGAGED", COL_ACCENT_BLUE

    cam_ready = live_calib.cal_status == CalStatus.CALIBRATED

    banner = (banner_text if banner_text and now < banner_until else "")

    lc_chip = None
    if lane_change_active:
        lc_chip = "L" if lane_change_idx == DESIRE_LANE_CHANGE_LEFT else "R"

    # Compact dev stack — the diagnostics power users expect (H toggles).
    sc = (255, 200, 80) if manual.steer_override else (255, 255, 255)
    dev_lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"{eng_label}   view={view_mode}   {fps:5.1f} fps   "
         f"v={v_ego * 3.6:5.1f} km/h", eng_col),
    ]
    if flow.calibrating:
        dev_lines.append((f"CALIB {flow.step.value} {flow.progress * 100:.0f}%  "
                          f"{flow.hint(v_real, bool(pad and pad.engaged))}",
                          (80, 255, 255)))
    dev_lines += [
        (f"steer cmd: {steer:+.3f} [{'MANUAL' if manual.steer_override else 'AI'}]"
         f"   target wheel: {lat_ctrl.last_target_wheel:+.4f} rad   "
         f"auth={lat_ctrl.last_authority:.2f} curve={lat_ctrl.last_curve_gain:.2f}"
         f"{'  +LC' if lat_ctrl.last_in_lane_change else ''}", sc),
        (f"  axis trim={lat_ctrl.axis_trim_state:+.4f} bias={ctrl_cfg.axis_bias:+.3f}"
         f"  trim={'FROZEN[' + lat_ctrl.last_trim_frozen_reason + ']' if lat_ctrl.last_trim_frozen_reason else 'ACTIVE'}",
         (180, 200, 255)),
        (f"throttle {throttle_out:.2f} brake {brake_out:.2f}   "
         f"v_tgt={long_ctrl.last_v_target:5.1f} a_cmd={long_ctrl.last_a_cmd:+.2f}"
         f" scale={long_ctrl.speed_scale:.3f}"
         f"{'  AEB!' if long_ctrl.last_aeb else ''}", (200, 200, 255)),
        (f"corner v_safe="
         f"{'inf' if long_ctrl.last_v_safe_corner == float('inf') else f'{long_ctrl.last_v_safe_corner:.1f}'}"
         f"  ACC prob={long_ctrl.last_lead_prob:.2f}", (160, 200, 255)),
        (nav.hud_line(), (180, 220, 180) if nav.queue_len > 0 else (140, 140, 140))
        if nav.queue_len > 0 or route_nav.guide is None else
        (route_nav.hud_line(), (180, 220, 180) if route_nav.active else (140, 140, 140)),
        (f"plan k={lat_ctrl.last_curvature:+.5f}  yaw pred/act "
         f"{pred_yaw_safe(decoded, ctrl_cfg):+.3f}/"
         f"{actual_yaw if actual_yaw is not None else 0:+.3f}", (255, 255, 255)),
        (f"wheel {wheel_angle if wheel_angle is not None else 0:+.3f} rad   "
         f"gameSteer {game_steer if game_steer is not None else 0:+.3f}",
         (255, 255, 255)),
        (f"LIVEPARAMS a={live_params.a_linear:.2f} b={live_params.b_quad:.4f} "
         f"c={live_params.c_bias:+.3f}  n={live_params.session_samples}  "
         f"{live_params.trust_level}",
         (80, 255, 80) if live_params.trusted() else (200, 200, 80)),
        (f"LIVECALIB {live_calib.status_label}  blocks={live_calib.blocks}  "
         f"fill={live_calib.block_progress * 100:.0f}%  "
         f"pitch={live_calib.pitch_estimate or 0:+.2f} "
         f"h={live_calib.height_estimate or 0:.2f}m",
         (80, 255, 80) if cam_ready else (200, 200, 80)),
        (f"FOV {calib_fov_line(flow)}",
         (160, 200, 255) if flow.step is Step.FOV else (80, 255, 80)),
        (f"{fps:5.1f} fps   SimSteer v{__version__}", (255, 255, 255)),
    ]
    if blocked_reason and not (pad and pad.engaged):
        dev_lines.insert(1, (f"cannot engage: {blocked_reason}", COL_ACCENT_BLUE))

    return HudState(
        engaged=bool(pad and pad.engaged),
        engaged_label=eng_label,
        engaged_color=eng_col,
        banner_text=banner,
        banner_color=banner_color,
        calibration=calibration_view(flow=flow, v_ego=v_real,
                                     engaged=bool(pad and pad.engaged)),
        warnings=(
            [blocked_reason]
            if blocked_reason and not (pad and pad.engaged)
            and blocked_reason != flow.engage_block()
            else []
        ),
        v_ego_mps=v_real,
        max_speed_mps=ctrl_cfg.max_speed_mps,
        acc_enabled=ctrl_cfg.lead_follow_enabled,
        telemetry_status="Connected" if v_real is not None else "Unavailable",
        probe_active=(probe.last_gate == "active"),
        manual_override=(manual.steer_override or manual.long_override),
        lane_change=lc_chip,
        nav=route_nav.hud_chip(),
        lead_following=(ctrl_cfg.lead_follow_enabled
                        and long_ctrl.last_lead_prob > ctrl_cfg.lead_min_prob),
        aeb=bool(long_ctrl.last_aeb),
        fps=fps,
        version=__version__,
        lookahead_s=ctrl_cfg.lookahead_s,
        fit_a=live_params.a_linear,
        fit_b=live_params.b_quad,
        fit_c=live_params.c_bias,
        fit_samples=max(live_params.samples, live_params.session_samples),
        fit_locked=live_params.locked,
        dev_lines=dev_lines,
    )


def calib_fov_line(flow: CalibFlow) -> str:
    solver = flow.fov_solver
    if flow.step is Step.FOV:
        if flow.fov_proposal is not None:
            return f"proposed {flow.fov_proposal:.1f}"
        est = f" est={solver.estimate:.1f}" if solver.estimate else ""
        cands = (" cand=" + ",".join(f"{c:.0f}" for c in solver.candidates)
                 if solver.candidates else "")
        return f"{solver.stage} {solver.samples} samples{est}{cands}"
    return f"{flow.calib.fov_h_deg:.1f} ({flow.fov_source or 'saved'})"


def _lane_offset(decoded) -> float | None:
    """Metres from the ego lane centre, when both ego lines are seen."""
    prob = decoded.lane_lines_prob
    if prob is None or len(prob) < 3 or prob[1] < 0.5 or prob[2] < 0.5:
        return None
    return -float(decoded.lane_lines[1, 0, 0] + decoded.lane_lines[2, 0, 0]) / 2.0


def pred_yaw_safe(decoded, ctrl_cfg) -> float:
    return float(np.interp(ctrl_cfg.lookahead_s,
                           np.asarray(T_IDXS, dtype=np.float32),
                           decoded.plan[:, 14]))
