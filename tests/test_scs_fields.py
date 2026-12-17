"""Extra SCS telemetry fields: layout pins and reads from a synthetic buffer.

The offsets are computed from the plugin header's C++ layout (see
tests/scs_header_layout.py). Before trusting that computation for new fields
it must reproduce the zone boundaries printed in the header and every offset
`scs_shm.py` already verified on a live game.
"""

from __future__ import annotations

import ctypes
import math
import struct

import pytest

import scs_header_layout as layout
from simsteer.runtime.telemetry import scs_fields as sf
from simsteer.runtime.telemetry import scs_shm


# --- layout ---------------------------------------------------------------

def test_computed_layout_matches_header_zone_boundaries():
    for start, member in layout.ZONE_FIRST_MEMBER.items():
        assert getattr(layout.ScsTelemetryMap, member).offset == start, member
    assert ctypes.sizeof(layout.ScsTrailer) == layout.HEADER_TRAILER_SIZE
    assert ctypes.sizeof(layout.ScsTelemetryMap) == 6000 + 10 * layout.HEADER_TRAILER_SIZE
    assert ctypes.sizeof(layout.ScsTelemetryMap) <= scs_shm.SHARED_MEM_SIZE


@pytest.mark.parametrize("path, expected", [
    # Offsets verified against a live game (scs_shm.py).
    (("truck_f", "speed"), scs_shm.OFF_TRUCK_SPEED),
    (("truck_f", "userSteer"), scs_shm.OFF_TRUCK_USER_STEER),
    (("truck_f", "gameSteer"), scs_shm.OFF_TRUCK_GAME_STEER),
    (("truck_f", "truck_wheelSteering"), scs_shm.OFF_TRUCK_WHEEL_STEERING),
    (("truck_fv", "cabinAVY"), scs_shm.OFF_CABIN_AV_Y),
    (("config_s", "truckBrandId"), scs_shm.OFF_TRUCK_BRAND_ID),
    (("config_s", "truckId"), scs_shm.OFF_TRUCK_ID),
    (("sdkActive",), scs_shm.OFF_SDK_ACTIVE),
    (("paused",), scs_shm.OFF_PAUSED),
    (("time",), scs_shm.OFF_TIME),
    (("scs_values", "telemetry_plugin_revision"), scs_shm.OFF_PLUGIN_REV),
    (("scs_values", "game"), scs_shm.OFF_GAME),
])
def test_layout_reproduces_the_verified_offsets(path, expected):
    assert layout.offset(*path) == expected


@pytest.mark.parametrize("path, constant, expected", [
    (("common_i", "restStop"), "OFF_REST_STOP", 500),
    (("config_f", "cargoMass"), "OFF_CARGO_MASS", 748),
    (("truck_f", "cruiseControlSpeed"), "OFF_CRUISE_SET_SPEED", 988),
    (("truck_f", "fuelRange"), "OFF_FUEL_RANGE", 1008),
    (("truck_f", "routeDistance"), "OFF_ROUTE_DISTANCE", 1060),
    (("truck_f", "routeTime"), "OFF_ROUTE_TIME", 1064),
    (("truck_f", "speedLimit"), "OFF_SPEED_LIMIT", 1068),
    (("truck_b", "blinkerLeftActive"), "OFF_BLINKER_LEFT_ACTIVE", 1578),
    (("truck_b", "blinkerRightActive"), "OFF_BLINKER_RIGHT_ACTIVE", 1579),
    (("truck_b", "cruiseControl"), "OFF_CRUISE_ACTIVE", 1589),
    (("trailer", "trailer", 0, "com_b", "attached"), "OFF_TRAILER_ATTACHED", 6080),
])
def test_every_table_offset_is_pinned_to_the_computed_layout(path, constant, expected):
    assert layout.offset(*path) == expected
    assert getattr(sf, constant) == expected


def test_shared_handling_offsets_agree_with_scs_shm():
    assert sf.OFF_SDK_ACTIVE == scs_shm.OFF_SDK_ACTIVE
    assert sf.OFF_PAUSED == scs_shm.OFF_PAUSED
    assert sf.OFF_TIME == scs_shm.OFF_TIME
    assert sf.OFF_PLUGIN_REV == scs_shm.OFF_PLUGIN_REV


# --- reads ----------------------------------------------------------------

def make_buffer(rev: int = 12, active: bool = True, paused: bool = False,
                time_us: int = 1000) -> bytearray:
    buf = bytearray(sf.BUFFER_SIZE)
    buf[sf.OFF_SDK_ACTIVE] = int(active)
    buf[sf.OFF_PAUSED] = int(paused)
    struct.pack_into("<Q", buf, sf.OFF_TIME, time_us)
    struct.pack_into("<I", buf, sf.OFF_PLUGIN_REV, rev)
    return buf


def put_float(buf: bytearray, offset: int, value: float) -> None:
    struct.pack_into("<f", buf, offset, value)


def populated() -> bytearray:
    buf = make_buffer()
    put_float(buf, sf.OFF_SPEED_LIMIT, 22.2222)         # 80 km/h
    put_float(buf, sf.OFF_CRUISE_SET_SPEED, 19.4444)    # 70 km/h
    buf[sf.OFF_CRUISE_ACTIVE] = 1
    buf[sf.OFF_BLINKER_LEFT_ACTIVE] = 1
    buf[sf.OFF_BLINKER_RIGHT_ACTIVE] = 0
    buf[sf.OFF_TRAILER_ATTACHED] = 1
    put_float(buf, sf.OFF_CARGO_MASS, 18000.0)
    put_float(buf, sf.OFF_FUEL_RANGE, 640.5)             # km
    struct.pack_into("<i", buf, sf.OFF_REST_STOP, 90)    # in-game minutes
    put_float(buf, sf.OFF_ROUTE_DISTANCE, 123456.0)
    put_float(buf, sf.OFF_ROUTE_TIME, 5400.0)
    return buf


def test_each_field_reads_back_in_si_units():
    f = sf.read_fields(populated())
    assert f.speed_limit_mps == pytest.approx(22.2222, rel=1e-6)
    assert f.cruise_set_mps == pytest.approx(19.4444, rel=1e-6)
    assert f.cruise_active is True
    assert f.blinker_left is True
    assert f.blinker_right is False
    assert f.trailer_attached is True
    assert f.cargo_mass_kg == 18000.0
    assert f.fuel_range_m == pytest.approx(640_500.0)   # km -> m
    assert f.rest_stop_s == 5400.0                      # minutes -> s
    assert f.nav_distance_m == 123456.0
    assert f.nav_time_s == 5400.0


def test_fields_do_not_bleed_into_each_other():
    buf = make_buffer()
    put_float(buf, sf.OFF_SPEED_LIMIT, 13.0)
    f = sf.read_fields(buf)
    assert f.speed_limit_mps == 13.0
    assert f.cruise_set_mps == 0.0 and f.nav_distance_m == 0.0
    assert f.cruise_active is False and f.trailer_attached is False


def test_speed_limit_zero_means_no_limit_and_stays_distinct_from_none():
    f = sf.read_fields(make_buffer())
    assert f.speed_limit_mps == 0.0
    assert f.speed_limit_mps is not None
    assert sf.read_fields(None).speed_limit_mps is None


@pytest.mark.parametrize("kwargs", [
    {"rev": 11}, {"rev": 13}, {"rev": 0},
    {"active": False}, {"paused": True}, {"time_us": 0},
])
def test_inactive_or_wrong_revision_gives_none_everywhere(kwargs):
    buf = populated()
    ref = make_buffer(**kwargs)
    buf[:sf.OFF_PLUGIN_REV + 4] = ref[:sf.OFF_PLUGIN_REV + 4]
    assert sf.read_fields(buf) == sf.NO_FIELDS
    assert all(v is None for v in sf.read_fields(buf))


@pytest.mark.parametrize("offset, name", [
    (sf.OFF_SPEED_LIMIT, "speed_limit_mps"),
    (sf.OFF_CRUISE_SET_SPEED, "cruise_set_mps"),
    (sf.OFF_CARGO_MASS, "cargo_mass_kg"),
    (sf.OFF_FUEL_RANGE, "fuel_range_m"),
    (sf.OFF_ROUTE_DISTANCE, "nav_distance_m"),
    (sf.OFF_ROUTE_TIME, "nav_time_s"),
])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0])
def test_non_finite_or_negative_float_gives_none(offset, name, bad):
    buf = populated()
    put_float(buf, offset, bad)
    f = sf.read_fields(buf)
    assert getattr(f, name) is None
    others = [v for k, v in f._asdict().items() if k != name]
    assert sum(v is None for v in others) == 0   # one bad field does not blank the rest


@pytest.mark.parametrize("offset, name", [
    (sf.OFF_CRUISE_ACTIVE, "cruise_active"),
    (sf.OFF_BLINKER_LEFT_ACTIVE, "blinker_left"),
    (sf.OFF_BLINKER_RIGHT_ACTIVE, "blinker_right"),
    (sf.OFF_TRAILER_ATTACHED, "trailer_attached"),
])
def test_bool_byte_other_than_zero_or_one_gives_none(offset, name):
    buf = populated()
    buf[offset] = 0x7F
    assert getattr(sf.read_fields(buf), name) is None


def test_short_buffer_gives_none_not_an_exception():
    short = bytes(populated()[:sf.OFF_SPEED_LIMIT + 2])
    assert sf.speed_limit_mps(short) is None
    assert sf.trailer_attached(short) is None
    assert sf.rest_stop_s(short[:sf.OFF_REST_STOP + 1]) is None
    f = sf.read_fields(short)
    assert f.speed_limit_mps is None and f.trailer_attached is None
    assert f.cruise_set_mps is not None            # that part of the buffer is there
    assert sf.read_fields(short[:20]) == sf.NO_FIELDS   # cut before the revision


def test_reads_from_any_bytes_like_buffer():
    raw = bytes(populated())
    for buf in (raw, bytearray(raw), memoryview(raw)):
        assert sf.read_fields(buf).nav_time_s == 5400.0


# --- ScsFields ------------------------------------------------------------

class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_scsfields_reads_through_the_buffer_callable():
    buf = populated()
    fields = sf.ScsFields(lambda: buf, clock=Clock())
    assert fields.speed_limit_mps() == pytest.approx(22.2222, rel=1e-6)
    assert fields.cruise_active() is True
    assert fields.blinker_left() is True
    assert fields.blinker_right() is False
    assert fields.trailer_attached() is True
    assert fields.cargo_mass_kg() == 18000.0
    assert fields.fuel_range_m() == pytest.approx(640_500.0)
    assert fields.rest_stop_s() == 5400.0
    assert fields.nav_distance_m() == 123456.0
    assert fields.nav_time_s() == 5400.0
    assert fields.cruise_set_mps() == pytest.approx(19.4444, rel=1e-6)
    assert fields.read() == sf.read_fields(buf)


def test_scsfields_without_a_buffer_is_all_none():
    fields = sf.ScsFields(lambda: None, clock=Clock())
    assert fields.read() == sf.NO_FIELDS
    assert fields.speed_limit_mps() is None
    assert fields.trailer_attached() is None


def test_scsfields_treats_a_frozen_timestamp_as_inactive():
    clock, buf = Clock(), populated()
    fields = sf.ScsFields(lambda: buf, clock=clock)
    assert fields.speed_limit_mps() is not None
    clock.now += 0.9
    assert fields.speed_limit_mps() is not None
    clock.now += 0.2                       # timestamp has not moved for 1.1 s
    assert fields.read() == sf.NO_FIELDS
    struct.pack_into("<Q", buf, sf.OFF_TIME, 2000)   # plugin alive again
    assert fields.speed_limit_mps() is not None


def test_scsfields_follows_a_buffer_that_goes_away_and_returns():
    holder = {"buf": populated()}
    fields = sf.ScsFields(lambda: holder["buf"], clock=Clock())
    assert fields.nav_time_s() == 5400.0
    holder["buf"] = None
    assert fields.nav_time_s() is None
    holder["buf"] = populated()
    assert fields.nav_time_s() == 5400.0
