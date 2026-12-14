"""The extra SCS fields through `ScsTelemetry` and `ReplayTelemetry`.

`ScsTelemetry` is built without the Windows mapping by handing it a
bytearray as its open map, as the other telemetry tests do. The nav test
makes the same `hasattr` / `update_destination` calls the loop makes each
frame, without importing the loop.
"""

from __future__ import annotations

import json
import math
import struct
from types import SimpleNamespace

import pytest

from simsteer.app.nav import NavManager
from simsteer.runtime.replay import (
    OPTIONAL_TELEMETRY_FIELDS, ReplayClock, ReplayTelemetry,
)
from simsteer.runtime.telemetry import (
    NoTelemetry, OPTIONAL_METHODS, Telemetry, optional,
)
from simsteer.runtime.telemetry import scs_fields as sf
from simsteer.runtime.telemetry import scs_shm


class FakeClock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    c = FakeClock()
    monkeypatch.setattr(scs_shm.time, "monotonic", c)
    return c


def synthetic_map() -> bytearray:
    buf = bytearray(scs_shm.SHARED_MEM_SIZE)
    buf[sf.OFF_SDK_ACTIVE] = 1
    struct.pack_into("<Q", buf, sf.OFF_TIME, 1000)
    struct.pack_into("<I", buf, sf.OFF_PLUGIN_REV, 12)
    struct.pack_into("<f", buf, sf.OFF_SPEED_LIMIT, 22.5)
    struct.pack_into("<f", buf, sf.OFF_CRUISE_SET_SPEED, 19.0)
    buf[sf.OFF_CRUISE_ACTIVE] = 1
    buf[sf.OFF_BLINKER_LEFT_ACTIVE] = 1
    buf[sf.OFF_TRAILER_ATTACHED] = 1
    struct.pack_into("<f", buf, sf.OFF_CARGO_MASS, 18000.0)
    struct.pack_into("<f", buf, sf.OFF_FUEL_RANGE, 500.0)
    struct.pack_into("<i", buf, sf.OFF_REST_STOP, 30)
    struct.pack_into("<f", buf, sf.OFF_ROUTE_DISTANCE, 80_000.0)
    struct.pack_into("<f", buf, sf.OFF_ROUTE_TIME, 3600.0)
    return buf


def scs_reader(buf: bytearray | None) -> scs_shm.ScsTelemetry:
    tel = scs_shm.ScsTelemetry.__new__(scs_shm.ScsTelemetry)
    tel._mm = buf
    tel._timestamp = None
    tel._progress_at = scs_shm.time.monotonic()
    return tel


EXPECTED = {
    "speed_limit_mps": 22.5,
    "cruise_set_mps": 19.0,
    "cruise_active": True,
    "blinker_left": True,
    "blinker_right": False,
    "trailer_attached": True,
    "cargo_mass_kg": 18000.0,
    "fuel_range_m": 500_000.0,
    "rest_stop_s": 1800.0,
    "nav_distance_m": 80_000.0,
    "nav_time_s": 3600.0,
}


def test_optional_methods_match_the_replay_fields_and_the_expected_table():
    assert set(OPTIONAL_METHODS) == set(OPTIONAL_TELEMETRY_FIELDS) == set(EXPECTED)


# --- ScsTelemetry ---------------------------------------------------------

@pytest.mark.parametrize("name, value", EXPECTED.items())
def test_scs_telemetry_returns_each_value_from_the_map(clock, name, value):
    got = getattr(scs_reader(synthetic_map()), name)()
    assert got == pytest.approx(value) if not isinstance(value, bool) else got is value


@pytest.mark.parametrize("name", EXPECTED)
def test_scs_telemetry_is_none_without_a_map(clock, name):
    assert getattr(scs_reader(None), name)() is None


@pytest.mark.parametrize("name", EXPECTED)
@pytest.mark.parametrize("breakage", ["paused", "inactive", "no_timestamp", "wrong_revision"])
def test_scs_telemetry_is_none_while_the_plugin_is_not_live(clock, name, breakage):
    buf = synthetic_map()
    if breakage == "paused":
        buf[sf.OFF_PAUSED] = 1
    elif breakage == "inactive":
        buf[sf.OFF_SDK_ACTIVE] = 0
    elif breakage == "no_timestamp":
        struct.pack_into("<Q", buf, sf.OFF_TIME, 0)
    else:
        struct.pack_into("<I", buf, sf.OFF_PLUGIN_REV, 11)
    assert getattr(scs_reader(buf), name)() is None


@pytest.mark.parametrize("name", EXPECTED)
def test_scs_telemetry_is_none_when_the_timestamp_stalls(clock, name):
    tel = scs_reader(synthetic_map())
    assert getattr(tel, name)() is not None
    clock.now += 2.0                      # timestamp frozen for 2 s
    assert getattr(tel, name)() is None
    struct.pack_into("<Q", tel._mm, sf.OFF_TIME, 2000)   # plugin alive again
    assert getattr(tel, name)() is not None


@pytest.mark.parametrize("name, offset", [
    ("speed_limit_mps", sf.OFF_SPEED_LIMIT),
    ("cruise_set_mps", sf.OFF_CRUISE_SET_SPEED),
    ("cargo_mass_kg", sf.OFF_CARGO_MASS),
    ("fuel_range_m", sf.OFF_FUEL_RANGE),
    ("nav_distance_m", sf.OFF_ROUTE_DISTANCE),
])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -1.0])
def test_scs_telemetry_is_none_for_a_non_finite_or_negative_float(clock, name, offset, bad):
    buf = synthetic_map()
    struct.pack_into("<f", buf, offset, bad)
    assert getattr(scs_reader(buf), name)() is None


def test_scs_telemetry_is_none_for_a_non_finite_nav_time(clock):
    buf = synthetic_map()
    struct.pack_into("<f", buf, sf.OFF_ROUTE_TIME, math.nan)
    assert scs_reader(buf).nav_time_s() is None


@pytest.mark.parametrize("name, offset", [
    ("cruise_active", sf.OFF_CRUISE_ACTIVE),
    ("blinker_left", sf.OFF_BLINKER_LEFT_ACTIVE),
    ("blinker_right", sf.OFF_BLINKER_RIGHT_ACTIVE),
    ("trailer_attached", sf.OFF_TRAILER_ATTACHED),
])
def test_scs_telemetry_is_none_for_a_byte_that_is_not_a_bool(clock, name, offset):
    buf = synthetic_map()
    buf[offset] = 0x7F
    assert getattr(scs_reader(buf), name)() is None


def test_scs_telemetry_is_none_for_a_short_map(clock):
    tel = scs_reader(synthetic_map()[:sf.OFF_ROUTE_DISTANCE + 2])
    assert tel.nav_distance_m() is None
    assert tel.nav_time_s() is None
    assert tel.speed_limit_mps() is None
    assert tel.trailer_attached() is None
    assert tel.cruise_set_mps() == pytest.approx(19.0)   # that part is there


def test_extras_do_not_disturb_the_existing_readers(clock):
    buf = synthetic_map()
    struct.pack_into("<f", buf, scs_shm.OFF_TRUCK_SPEED, 20.0)
    tel = scs_reader(buf)
    assert tel.speed_limit_mps() == pytest.approx(22.5)
    assert tel.speed_mps() == 20.0


def test_a_constructed_scs_telemetry_reads_the_extras(clock, monkeypatch):
    class Mapping(bytearray):
        def close(self):
            pass

    buf = Mapping(synthetic_map())
    monkeypatch.setattr(scs_shm, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(scs_shm.mmap, "mmap", lambda *a, **kw: buf)
    tel = scs_shm.ScsTelemetry()
    assert tel.available
    assert tel.speed_limit_mps() == pytest.approx(22.5)
    assert tel.nav_time_s() == 3600.0


def test_unconstructed_non_windows_scs_telemetry_answers_none():
    tel = scs_shm.ScsTelemetry()           # no mapping off Windows
    assert tel.speed_limit_mps() is None and tel.nav_distance_m() is None


# --- navigation: the loop's per-frame call --------------------------------

def drive_nav(tel) -> NavManager:
    """The call the loop makes every frame."""
    nav = NavManager()
    if hasattr(tel, "nav_distance_m"):
        nav.update_destination(tel.nav_distance_m(), tel.nav_time_s())
    return nav


def test_nav_gets_the_route_distance_and_time(clock):
    nav = drive_nav(scs_reader(synthetic_map()))
    assert nav.dest_distance_m == 80_000.0
    assert nav.dest_time_s == 3600.0
    assert "dest: 80.0 km" in nav.hud_line() and "ETA 60 min" in nav.hud_line()


def test_the_sdk_no_route_zero_reads_as_none_for_the_nav(clock):
    buf = synthetic_map()
    struct.pack_into("<f", buf, sf.OFF_ROUTE_DISTANCE, 0.0)
    struct.pack_into("<f", buf, sf.OFF_ROUTE_TIME, 0.0)
    nav = drive_nav(scs_reader(buf))
    assert nav.dest_distance_m is None and nav.dest_time_s is None
    assert "dest" not in nav.hud_line() and "ETA" not in nav.hud_line()


def test_a_stray_route_time_without_a_distance_is_not_shown(clock):
    buf = synthetic_map()
    struct.pack_into("<f", buf, sf.OFF_ROUTE_DISTANCE, 0.0)
    nav = drive_nav(scs_reader(buf))
    assert nav.dest_distance_m is None and nav.dest_time_s is None


def test_nav_with_no_map_and_with_a_reader_lacking_the_methods(clock):
    nav = drive_nav(scs_reader(None))
    assert nav.dest_distance_m is None and nav.dest_time_s is None
    nav = drive_nav(NoTelemetry())
    assert nav.dest_distance_m is None


# --- the Protocol and optional() ------------------------------------------

def test_the_protocol_still_matches_every_reader(tmp_path):
    (tmp_path / "telemetry.jsonl").write_text("")
    readers = [scs_reader(None), NoTelemetry(),
               ReplayTelemetry(tmp_path, ReplayClock())]
    for reader in readers:
        assert isinstance(reader, Telemetry), type(reader).__name__


def test_the_protocol_does_not_require_the_optional_methods():
    for name in OPTIONAL_METHODS:
        assert not hasattr(NoTelemetry, name)
    assert isinstance(NoTelemetry(), Telemetry)


def test_optional_returns_the_method_or_none(clock):
    tel = scs_reader(synthetic_map())
    assert optional(tel, "speed_limit_mps")() == pytest.approx(22.5)
    assert optional(NoTelemetry(), "speed_limit_mps") is None
    assert optional(SimpleNamespace(nav_time_s=None), "nav_time_s") is None


def test_optional_rejects_a_name_that_is_not_an_optional_method():
    with pytest.raises(ValueError):
        optional(NoTelemetry(), "speed_limit")
    with pytest.raises(ValueError):
        optional(NoTelemetry(), "speed_mps")


# --- replay ---------------------------------------------------------------

def write_clip(path, rows):
    path.mkdir(exist_ok=True)
    (path / "telemetry.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    return path


BASE = {"speed_mps": 20.0, "yaw_rate_rad_s": 0.0, "wheel_angle_rad": 0.0,
        "game_steer": 0.0, "user_steer": 0.0}


def test_replay_answers_the_optional_keys(tmp_path):
    row = {"t": 0.0, **BASE, **EXPECTED}
    tel = ReplayTelemetry(write_clip(tmp_path / "clip", [row]), ReplayClock())
    for name, value in EXPECTED.items():
        got = getattr(tel, name)()
        assert got == value and type(got) is type(value), name


def test_replay_is_none_for_a_clip_without_the_optional_keys(tmp_path):
    tel = ReplayTelemetry(write_clip(tmp_path / "old", [{"t": 0.0, **BASE}]),
                          ReplayClock())
    assert tel.speed_mps() == 20.0
    assert tel.available
    for name in OPTIONAL_METHODS:
        assert getattr(tel, name)() is None, name


def test_replay_follows_the_clock_and_goes_none_with_the_sample(tmp_path):
    rows = [{"t": 0.0, **BASE, "speed_limit_mps": 13.0},
            {"t": 1.0, **BASE, "speed_limit_mps": 22.0, "blinker_left": True}]
    clock = ReplayClock()
    tel = ReplayTelemetry(write_clip(tmp_path / "clip", rows), clock)
    assert tel.speed_limit_mps() == 13.0 and tel.blinker_left() is None
    clock._t = 1.0
    assert tel.speed_limit_mps() == 22.0 and tel.blinker_left() is True
    clock._t = 5.0                        # past the last sample
    assert tel.speed_limit_mps() is None and tel.blinker_left() is None


def test_replay_rejects_values_of_the_wrong_kind(tmp_path):
    row = {"t": 0.0, **BASE, "speed_limit_mps": "fast", "cruise_set_mps": True,
           "cruise_active": 1, "blinker_left": None, "nav_distance_m": None,
           "cargo_mass_kg": float("nan"), "fuel_range_m": float("inf")}
    tel = ReplayTelemetry(write_clip(tmp_path / "clip", [row]), ReplayClock())
    for name in ("speed_limit_mps", "cruise_set_mps", "cruise_active",
                 "blinker_left", "nav_distance_m", "cargo_mass_kg", "fuel_range_m"):
        assert getattr(tel, name)() is None, name


def test_replay_nav_feeds_the_loops_nav_call(tmp_path):
    rows = [{"t": 0.0, **BASE, "nav_distance_m": 5000.0, "nav_time_s": 300.0}]
    nav = drive_nav(ReplayTelemetry(write_clip(tmp_path / "clip", rows), ReplayClock()))
    assert (nav.dest_distance_m, nav.dest_time_s) == (5000.0, 300.0)
    old = drive_nav(ReplayTelemetry(write_clip(tmp_path / "old", [{"t": 0.0, **BASE}]),
                                    ReplayClock()))
    assert old.dest_distance_m is None
