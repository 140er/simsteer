"""SCS shared-memory telemetry, for Euro Truck Simulator 2 and American
Truck Simulator.

RenCloud's scs-telemetry plugin publishes a `scsTelemetryMap_t` struct at
`Local\\SCSTelemetry` when the game loads it. Both SCS games use the same
plugin and layout.

The telemetry field offsets are ported verbatim from v1's proven
reader (PLUGIN_REVID 12 layout); do not "tidy" them — they are
computed from the C++ struct and a one-byte drift silently corrupts
speed/steering reads.

References:
  https://github.com/RenCloud/scs-sdk-plugin
"""

from __future__ import annotations

import math
import mmap
import struct
import sys
import time

from simsteer.runtime.telemetry.scs_fields import ScsFields


SHARED_MEM_NAME = "Local\\SCSTelemetry"
SHARED_MEM_SIZE = 32 * 1024

# Field offsets in scsTelemetryMap_t (PLUGIN_REVID 12). See header file
# tracked at .scs-sdk-plugin/scs-telemetry/inc/scs-telemetry-common.hpp.
OFF_SDK_ACTIVE = 0          # bool  (1 byte, then 3 bytes pad)
OFF_PAUSED = 4              # bool  (1 byte, then 3 bytes pad)
OFF_TIME = 8                # uint64 — non-zero when plugin is alive
OFF_PLUGIN_REV = 40         # uint32 telemetry_plugin_revision
OFF_GAME = 52               # uint32 (1=ETS2, 2=ATS, 0=unknown)
# 4th zone (floats) starts at 700. truck_f starts at 948 after common_f.scale
# (4 bytes) and config_f (244 bytes). truck_f layout:
#   speed, engineRpm, userSteer, userThrottle, userBrake, userClutch,
#   gameSteer, gameThrottle, gameBrake, gameClutch, cruiseControlSpeed, ...
OFF_TRUCK_SPEED = 948             # float m/s (negative when reversing)
OFF_TRUCK_ENGINE_RPM = 952        # float
OFF_TRUCK_USER_STEER = 956        # float -1..+1 — physical input from wheel/pad
OFF_TRUCK_GAME_STEER = 972        # float -1..+1 — final game-applied steering
# truck_wheelSteering[16] starts after the per-wheel suspension and velocity
# arrays. truck_f starts at 948; the 30 individual truck_f scalars take
# 120 bytes (948..1067), then 4 wheel arrays of 16 floats precede steering:
#   wheelSuspDeflection 1072, wheelVelocity 1136, wheelSteering 1200.
OFF_TRUCK_WHEEL_STEERING = 1200   # float[16] radians, per wheel
# 6th zone (vectors) starts at 1640. config_fv (228 bytes) -> truck_fv at 1868.
# truck_fv layout: lv_acc(12) av_acc(12) acc(12) aa_acc(12) cabinAV(12) cabinAA(12)
OFF_CABIN_AV_Y = 1920             # float rotations/s, cabin angular velocity Y
# Revision 12 config_s starts at 2300: brand ID, brand display name,
# truck ID, each a 64-byte NUL-terminated UTF-8 string.
OFF_TRUCK_BRAND_ID = 2300
OFF_TRUCK_ID = 2428
STRING_SIZE = 64


class ScsTelemetry:
    """Optional live source of v_ego (and later: current steering, heading)."""

    def __init__(self) -> None:
        self._mm: mmap.mmap | None = None
        self._timestamp = None
        self._progress_at = time.monotonic()
        self._fields: ScsFields | None = None
        if sys.platform != "win32":  # named mappings are a Windows API
            return
        try:
            self._mm = mmap.mmap(-1, SHARED_MEM_SIZE, SHARED_MEM_NAME,
                                 access=mmap.ACCESS_READ)
        except OSError:
            self._mm = None
            return
        # Sanity check: the mapping might exist with stale zeros if the
        # plugin was unloaded. Treat that as "not available" too.
        if not self._is_active():
            self._mm.close()
            self._mm = None

    @property
    def available(self) -> bool:
        return self._is_active()

    @property
    def needs_reconnect(self) -> bool:
        # Retain the progress clock across stalls. Reopening a frozen map
        # would incorrectly grant another second of "fresh" telemetry.
        return self._mm is None

    def _is_active(self) -> bool:
        if self._mm is None:
            return False
        sdk_active = self._mm[OFF_SDK_ACTIVE] != 0
        if not sdk_active or self._mm[OFF_PAUSED]:
            return False
        time_val = struct.unpack_from("<Q", self._mm, OFF_TIME)[0]
        now = time.monotonic()
        if time_val != self._timestamp:
            self._timestamp = time_val
            self._progress_at = now
        return time_val > 0 and now - self._progress_at < 1.0

    def _read_float(self, offset: int) -> float | None:
        if not self.available:
            return None
        try:
            return float(struct.unpack_from("<f", self._mm, offset)[0])
        except struct.error:
            return None

    def speed_mps(self) -> float | None:
        """Forward speed in m/s. Negative when reversing. None if no plugin."""
        v = self._read_float(OFF_TRUCK_SPEED)
        return v

    def game_steer(self) -> float | None:
        """Current game-applied steering in [-1, +1] (after sensitivity etc).
        Useful for closed-loop angle control; not used yet."""
        return self._read_float(OFF_TRUCK_GAME_STEER)

    def user_steer(self) -> float | None:
        """Raw input steering in [-1, +1] before in-game smoothing/sensitivity."""
        return self._read_float(OFF_TRUCK_USER_STEER)

    def _extra(self) -> ScsFields:
        """The extra-field reader over the open map, made on first use.

        It sees the map only while `available` holds, so the extra readers
        share the speed and steering readers' pause, inactivity and stall
        gating."""
        if getattr(self, "_fields", None) is None:
            self._fields = ScsFields(lambda: self._mm if self.available else None,
                                     clock=lambda: time.monotonic())
        return self._fields

    def speed_limit_mps(self) -> float | None:
        """Posted speed limit in m/s; 0.0 when none is posted."""
        return self._extra().speed_limit_mps()

    def cruise_set_mps(self) -> float | None:
        """In-game cruise control set speed in m/s; 0.0 when it is off."""
        return self._extra().cruise_set_mps()

    def cruise_active(self) -> bool | None:
        return self._extra().cruise_active()

    def blinker_left(self) -> bool | None:
        return self._extra().blinker_left()

    def blinker_right(self) -> bool | None:
        return self._extra().blinker_right()

    def trailer_attached(self) -> bool | None:
        return self._extra().trailer_attached()

    def cargo_mass_kg(self) -> float | None:
        """Cargo mass in kg; 0.0 without a job."""
        return self._extra().cargo_mass_kg()

    def fuel_range_m(self) -> float | None:
        return self._extra().fuel_range_m()

    def rest_stop_s(self) -> float | None:
        """In-game seconds until the next rest stop."""
        return self._extra().rest_stop_s()

    def nav_distance_m(self) -> float | None:
        """Route distance in metres; None while there is no active route.

        The SDK reports 0 without a route. `NavManager.update_destination`
        would store that 0 and show "dest: 0.0 km", so no route reads as
        None, the same as an unreadable map."""
        distance = self._extra().nav_distance_m()
        return distance if distance else None

    def nav_time_s(self) -> float | None:
        """Route time in seconds; None while there is no active route."""
        time_s = self._extra().nav_time_s()
        return time_s if time_s and self.nav_distance_m() else None

    @property
    def vehicle_identity_supported(self) -> bool:
        if self._mm is None:
            return True  # Connection/identity is pending.
        try:
            return struct.unpack_from("<I", self._mm, OFF_PLUGIN_REV)[0] in (0, 12)
        except struct.error:
            return False

    def vehicle_id(self) -> str | None:
        """Stable truck type from revision 12; retain it across pauses.

        No player identifiers, registration plates or display names enter
        the calibration context. Other layouts omit vehicle identity.
        """
        if self._mm is None:
            return None
        try:
            if struct.unpack_from("<I", self._mm, OFF_PLUGIN_REV)[0] != 12:
                return None
            parts = [bytes(self._mm[offset:offset + STRING_SIZE]).split(b"\0", 1)[0].decode("utf-8")
                     for offset in (OFF_TRUCK_BRAND_ID, OFF_TRUCK_ID)]
            return ":".join(parts) if all(parts) else None
        except (struct.error, UnicodeError):
            return None

    def wheel_angle_rad(self, wheelbase_m: float = 1.0) -> float | None:
        """Mean steering angle of the front (steering) wheels, in radians.

        SCS publishes `truck.wheel.steering` in *rotations* (one full turn
        = 1.0; the SDK header documents a typical range of <-0.25, 0.25>).
        We multiply by 2π to convert to radians, which is what the
        controller and LiveParams assume their inputs are in. Without
        this, LiveParams fits axis-vs-rotations and the controller
        inverts that fit using a target in radians — units cancel
        wrong and the commanded axis comes out ~2π× too small, so the
        truck barely steers.

        Reads truck_wheelSteering[0..3] and returns the mean (in rad) of
        non-zero entries. Most trucks steer on wheels 0 and 1 (front
        axle); some 8x4 trucks steer the second axle too.

        `wheelbase_m` is accepted for interface compatibility with
        `ACTelemetry.wheel_angle_rad` (which derives the angle from
        yaw rate); ETS2 reports the real value so the arg is unused.
        """
        del wheelbase_m
        if not self.available:
            return None
        try:
            arr = struct.unpack_from("<4f", self._mm, OFF_TRUCK_WHEEL_STEERING)
            if not all(math.isfinite(a) for a in arr):
                return float("nan")  # preserve the fault for the loop's stop guard
            nz = [a for a in arr if abs(a) > 1e-6]
            mean_rot = float(sum(nz) / len(nz)) if nz else 0.0
            return mean_rot * 2.0 * math.pi
        except struct.error:
            return None

    def yaw_rate_rad_s(self) -> float | None:
        """Cabin angular velocity around the vertical axis (rad/s)."""
        turns_per_s = self._read_float(OFF_CABIN_AV_Y)
        return None if turns_per_s is None else turns_per_s * math.tau

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None

