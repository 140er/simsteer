"""Extra fields from the SCS shared-memory telemetry (ETS2 and ATS).

RenCloud's scs-telemetry plugin publishes one `scsTelemetryMap_t` at
`Local\\SCSTelemetry`; `scs_shm.py` reads speed and steering from it. This
module reads the rest of what driver-assist features need: the posted speed
limit, the in-game cruise control, the blinkers, the trailer, fuel range, the
rest stop and the route advisor's distance and time.

Offsets come from computing the C++ struct layout of `scs-telemetry-common.hpp`
(scs-telemetry/inc; PLUGIN_REVID 12, last upstream commit dated 2023-09-21)
zone by zone. The same computation reproduces every offset `scs_shm.py`
already verified on a live game (speed 948, user steer 956, game steer 972,
wheel steering 1200, cabin angular velocity 1920, brand 2300, truck id 2428),
and `tests/test_scs_fields.py` pins it. Do not edit an offset by hand; a
one-byte drift silently corrupts reads.

Units are converted to SI at the boundary. The SDK publishes fuel range in
km and the next rest stop in in-game minutes; everything else is already in
m, m/s, s or kg.

Every reader returns None when the value cannot be trusted: plugin inactive,
paused or stalled, a revision other than 12, a short buffer, or a non-finite
or out-of-range value. A real zero stays a zero: a speed limit of 0 means "no
limit posted", a cruise set speed of 0 means cruise control is off, and a
route distance of 0 means no active route.

References:
  https://github.com/RenCloud/scs-sdk-plugin
"""

from __future__ import annotations

import math
import mmap
import struct
import time
from typing import Callable, NamedTuple, Optional, TypeVar


PLUGIN_REVID = 12

# Handling values and revision (zones 1 and 2); same constants as scs_shm.py.
OFF_SDK_ACTIVE = 0          # bool
OFF_PAUSED = 4              # bool
OFF_TIME = 8                # uint64, non-zero while the plugin is alive
OFF_PLUGIN_REV = 40         # uint32 telemetry_plugin_revision

# Zone 3 (ints, from 500).
OFF_REST_STOP = 500         # int32 common_i.restStop, in-game minutes

# Zone 4 (floats, from 700). config_f starts at 704, truck_f at 948.
OFF_CARGO_MASS = 748        # float config_f.cargoMass, kg (0 without a job)
OFF_CRUISE_SET_SPEED = 988  # float truck_f.cruiseControlSpeed, m/s (0 = off)
OFF_FUEL_RANGE = 1008       # float truck_f.fuelRange, km
OFF_ROUTE_DISTANCE = 1060   # float truck_f.routeDistance, m
OFF_ROUTE_TIME = 1064       # float truck_f.routeTime, s
OFF_SPEED_LIMIT = 1068      # float truck_f.speedLimit, m/s (0 = none)

# Zone 5 (bools, from 1500); truck_b starts at 1566.
OFF_BLINKER_LEFT_ACTIVE = 1578    # bool truck_b.blinkerLeftActive
OFF_BLINKER_RIGHT_ACTIVE = 1579   # bool truck_b.blinkerRightActive
OFF_CRUISE_ACTIVE = 1589          # bool truck_b.cruiseControl (set speed > 0)

# Zone 14 (trailers, from 6000): trailer[0].com_b.attached.
OFF_TRAILER_ATTACHED = 6080

BUFFER_SIZE = 32 * 1024

_M_PER_KM = 1000.0
_S_PER_MINUTE = 60.0
_STALL_S = 1.0  # same freshness window as ScsTelemetry._is_active

Buffer = bytes | bytearray | memoryview | mmap.mmap
T = TypeVar("T")


class Fields(NamedTuple):
    """One snapshot of the extra fields; any member may be None (unreadable)."""

    speed_limit_mps: Optional[float]     # 0.0 = no limit posted
    cruise_set_mps: Optional[float]      # 0.0 = cruise control off
    cruise_active: Optional[bool]
    blinker_left: Optional[bool]
    blinker_right: Optional[bool]
    trailer_attached: Optional[bool]
    cargo_mass_kg: Optional[float]       # 0.0 without a job
    fuel_range_m: Optional[float]
    rest_stop_s: Optional[float]         # in-game seconds until the next rest stop
    nav_distance_m: Optional[float]      # 0.0 = no active route
    nav_time_s: Optional[float]


NO_FIELDS = Fields(*([None] * len(Fields._fields)))


def _float(buf: Buffer, offset: int) -> float | None:
    """A finite float32 at `offset`, else None."""
    try:
        value = struct.unpack_from("<f", buf, offset)[0]
    except struct.error:
        return None
    return float(value) if math.isfinite(value) else None


def _non_negative(buf: Buffer, offset: int, scale: float = 1.0) -> float | None:
    value = _float(buf, offset)
    if value is None or value < 0.0:
        return None
    return value * scale


def _flag(buf: Buffer, offset: int) -> bool | None:
    """A C++ bool byte: 0 or 1; anything else is not a bool the plugin wrote."""
    try:
        byte = buf[offset]
    except IndexError:
        return None
    return bool(byte) if byte in (0, 1) else None


def revision_supported(buf: Buffer) -> bool:
    try:
        return struct.unpack_from("<I", buf, OFF_PLUGIN_REV)[0] == PLUGIN_REVID
    except struct.error:
        return False


def plugin_running(buf: Buffer) -> bool:
    """The plugin is loaded, the game is running and not paused, rev 12.

    Stateless: whether the timestamp keeps advancing is `ScsFields`' job.
    """
    try:
        if buf[OFF_SDK_ACTIVE] == 0 or buf[OFF_PAUSED] != 0:
            return False
        if struct.unpack_from("<Q", buf, OFF_TIME)[0] == 0:
            return False
    except (IndexError, struct.error):
        return False
    return revision_supported(buf)


def speed_limit_mps(buf: Buffer) -> float | None:
    """Posted limit in m/s; 0.0 means no limit (not None)."""
    return _non_negative(buf, OFF_SPEED_LIMIT)


def cruise_set_mps(buf: Buffer) -> float | None:
    """In-game cruise control set speed in m/s; 0.0 when it is off."""
    return _non_negative(buf, OFF_CRUISE_SET_SPEED)


def cruise_active(buf: Buffer) -> bool | None:
    return _flag(buf, OFF_CRUISE_ACTIVE)


def blinker_left(buf: Buffer) -> bool | None:
    """Left blinker lever engaged (logical state, not the flashing light)."""
    return _flag(buf, OFF_BLINKER_LEFT_ACTIVE)


def blinker_right(buf: Buffer) -> bool | None:
    return _flag(buf, OFF_BLINKER_RIGHT_ACTIVE)


def trailer_attached(buf: Buffer) -> bool | None:
    return _flag(buf, OFF_TRAILER_ATTACHED)


def cargo_mass_kg(buf: Buffer) -> float | None:
    """Mass of the current job's cargo in kg; 0.0 without a job."""
    return _non_negative(buf, OFF_CARGO_MASS)


def fuel_range_m(buf: Buffer) -> float | None:
    """Estimated range on the current fuel, in metres (the SDK reports km)."""
    return _non_negative(buf, OFF_FUEL_RANGE, _M_PER_KM)


def rest_stop_s(buf: Buffer) -> float | None:
    """Time until the next rest stop in in-game seconds (the SDK reports
    in-game minutes). Negative values are passed through: the SDK does not
    document a floor."""
    try:
        minutes = struct.unpack_from("<i", buf, OFF_REST_STOP)[0]
    except struct.error:
        return None
    return minutes * _S_PER_MINUTE


def nav_distance_m(buf: Buffer) -> float | None:
    """Route advisor distance to the destination in metres."""
    return _non_negative(buf, OFF_ROUTE_DISTANCE)


def nav_time_s(buf: Buffer) -> float | None:
    """Route advisor time to the destination in seconds."""
    return _non_negative(buf, OFF_ROUTE_TIME)


def read_fields(buf: Buffer | None) -> Fields:
    """Every extra field from one buffer; all None unless the plugin runs."""
    if buf is None or not plugin_running(buf):
        return NO_FIELDS
    return Fields(
        speed_limit_mps=speed_limit_mps(buf),
        cruise_set_mps=cruise_set_mps(buf),
        cruise_active=cruise_active(buf),
        blinker_left=blinker_left(buf),
        blinker_right=blinker_right(buf),
        trailer_attached=trailer_attached(buf),
        cargo_mass_kg=cargo_mass_kg(buf),
        fuel_range_m=fuel_range_m(buf),
        rest_stop_s=rest_stop_s(buf),
        nav_distance_m=nav_distance_m(buf),
        nav_time_s=nav_time_s(buf),
    )


class ScsFields:
    """Reads the extra fields from whatever buffer `get_buffer` returns.

    `get_buffer` returns the mapped telemetry (any bytes-like) or None while
    it is not open. Like `ScsTelemetry`, a plugin whose timestamp stops
    advancing for a second counts as inactive, so a frozen map never serves
    stale limits.
    """

    def __init__(self, get_buffer: Callable[[], Buffer | None],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._get_buffer = get_buffer
        self._clock = clock
        self._timestamp: int | None = None
        self._progress_at = clock()

    def _live_buffer(self) -> Buffer | None:
        buf = self._get_buffer()
        if buf is None or not plugin_running(buf):
            return None
        stamp = struct.unpack_from("<Q", buf, OFF_TIME)[0]
        now = self._clock()
        if stamp != self._timestamp:
            self._timestamp = stamp
            self._progress_at = now
        return buf if now - self._progress_at < _STALL_S else None

    def read(self) -> Fields:
        """Snapshot of all fields; all None while the plugin is not live."""
        return read_fields(self._live_buffer())

    def _read_one(self, reader: Callable[[Buffer], T]) -> T | None:
        buf = self._live_buffer()
        return None if buf is None else reader(buf)

    def speed_limit_mps(self) -> float | None:
        return self._read_one(speed_limit_mps)

    def cruise_set_mps(self) -> float | None:
        return self._read_one(cruise_set_mps)

    def cruise_active(self) -> bool | None:
        return self._read_one(cruise_active)

    def blinker_left(self) -> bool | None:
        return self._read_one(blinker_left)

    def blinker_right(self) -> bool | None:
        return self._read_one(blinker_right)

    def trailer_attached(self) -> bool | None:
        return self._read_one(trailer_attached)

    def cargo_mass_kg(self) -> float | None:
        return self._read_one(cargo_mass_kg)

    def fuel_range_m(self) -> float | None:
        return self._read_one(fuel_range_m)

    def rest_stop_s(self) -> float | None:
        return self._read_one(rest_stop_s)

    def nav_distance_m(self) -> float | None:
        return self._read_one(nav_distance_m)

    def nav_time_s(self) -> float | None:
        return self._read_one(nav_time_s)
