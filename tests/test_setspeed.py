from __future__ import annotations

import math

import pytest

from simsteer.app import setspeed as ss
from simsteer.app.setspeed import SetSpeed, effective_cap, kmh_to_mps, mph_to_mps

SLIDER = kmh_to_mps(130)
DT = 0.05  # 20 Hz


def drive(modes_inputs, seconds, **fixed):
    """Run a SetSpeed at 20 Hz; yield (t, result) per frame."""
    s = SetSpeed()
    for i in range(round(seconds / DT)):
        t = i * DT
        yield t, s.update(dt=DT, **{**fixed, **modes_inputs(t)})


def test_conversions_round_trip():
    assert ss.mps_to_kmh(kmh_to_mps(90)) == pytest.approx(90)
    assert ss.mps_to_mph(mph_to_mps(55)) == pytest.approx(55)
    assert kmh_to_mps(36) == pytest.approx(10)
    assert mph_to_mps(1) == pytest.approx(0.44704)
    assert ss.chip_text(kmh_to_mps(80)) == "SET 80"
    assert ss.chip_text(mph_to_mps(55), "mph") == "SET 55"


def test_manual_is_the_slider_and_ignores_game_values():
    r = effective_cap("manual", SLIDER, DT, limit_mps=kmh_to_mps(50), cruise_mps=20, cruise_active=True)
    assert (r.cap_mps, r.reason) == (SLIDER, "slider")


def test_cruise_follows_game_set_speed():
    r = effective_cap("cruise", SLIDER, DT, cruise_mps=kmh_to_mps(80), cruise_active=True)
    assert r.cap_mps == pytest.approx(kmh_to_mps(80))
    assert r.reason == "cruise 80"


def test_limit_adds_offset():
    r = effective_cap("limit", SLIDER, DT, limit_mps=kmh_to_mps(60), offset_mps=kmh_to_mps(5))
    assert r.cap_mps == pytest.approx(kmh_to_mps(65))
    assert r.reason == "limit 60 +5"
    r = effective_cap("limit", SLIDER, DT, limit_mps=kmh_to_mps(60), offset_mps=kmh_to_mps(-5))
    assert r.cap_mps == pytest.approx(kmh_to_mps(55))
    assert r.reason == "limit 60 -5"
    r = effective_cap("limit", SLIDER, DT, limit_mps=kmh_to_mps(60))
    assert r.reason == "limit 60"


def test_mph_units_in_reason():
    r = effective_cap("limit", SLIDER, DT, limit_mps=mph_to_mps(55), units="mph")
    assert r.reason == "limit 55"
    assert r.cap_mps == pytest.approx(mph_to_mps(55))


@pytest.mark.parametrize("bad", [None, 0, 0.0, -3.0, math.nan, math.inf, -math.inf, "x"])
def test_unreadable_limit_falls_back_to_slider(bad):
    r = effective_cap("limit", SLIDER, DT, limit_mps=bad, offset_mps=3.0)
    assert r.cap_mps == SLIDER
    assert r.reason.endswith(": slider")


def test_zero_limit_means_no_limit_but_none_is_unreadable():
    assert effective_cap("limit", SLIDER, DT, limit_mps=0).reason == "no limit: slider"
    assert effective_cap("limit", SLIDER, DT, limit_mps=None).reason == "limit n/a: slider"


@pytest.mark.parametrize("bad", [None, 0, -1.0, math.nan, math.inf])
def test_unreadable_cruise_falls_back_to_slider(bad):
    r = effective_cap("cruise", SLIDER, DT, cruise_mps=bad, cruise_active=True)
    assert r.cap_mps == SLIDER


def test_cruise_inactive_or_unknown_falls_back_to_slider():
    for active in (False, None):
        r = effective_cap("cruise", SLIDER, DT, cruise_mps=20.0, cruise_active=active)
        assert r.cap_mps == SLIDER
    assert effective_cap("cruise", SLIDER, DT, cruise_mps=20.0, cruise_active=False).reason == (
        "cruise off: slider"
    )


def test_bad_offset_and_mode_never_raise():
    r = effective_cap("limit", SLIDER, DT, limit_mps=20.0, offset_mps=math.nan)
    assert r.cap_mps == pytest.approx(20.0)
    r = effective_cap("warp", SLIDER, DT, limit_mps=20.0)
    assert (r.cap_mps, r.reason) == (SLIDER, "slider")
    r = effective_cap("limit", SLIDER, math.nan, previous_cap_mps=SLIDER, limit_mps=20.0)
    assert r.cap_mps == SLIDER  # no time passed: no movement


@pytest.mark.parametrize("bad", [None, 0, -5.0, math.nan, math.inf])
def test_unusable_slider_uses_default_not_zero(bad):
    r = effective_cap("manual", bad, DT)
    assert r.cap_mps == ss.DEFAULT_SLIDER_CAP_MPS


def test_never_above_slider_and_never_below_floor():
    slider = kmh_to_mps(70)
    r = effective_cap("limit", slider, DT, limit_mps=kmh_to_mps(90), offset_mps=kmh_to_mps(10))
    assert r.cap_mps == slider
    assert r.reason.endswith("(max)")
    r = effective_cap("limit", slider, DT, limit_mps=kmh_to_mps(10))
    assert r.cap_mps == ss.MIN_CAP_MPS
    assert r.reason.endswith("(min)")
    # A slider below the floor still wins: the slider is the hard ceiling.
    r = effective_cap("limit", 3.0, DT, limit_mps=kmh_to_mps(10))
    assert r.cap_mps == 3.0


def test_slider_drop_applies_at_once_even_when_following():
    s = SetSpeed()
    s.update("cruise", SLIDER, DT, cruise_mps=kmh_to_mps(110), cruise_active=True)
    r = s.update("cruise", kmh_to_mps(60), DT, cruise_mps=kmh_to_mps(110), cruise_active=True)
    assert r.cap_mps == pytest.approx(kmh_to_mps(60))


def test_first_call_is_not_ramped():
    r = effective_cap("limit", SLIDER, DT, previous_cap_mps=None, limit_mps=kmh_to_mps(90))
    assert r.cap_mps == pytest.approx(kmh_to_mps(90))


def test_rising_limit_is_rate_bounded():
    lo, hi = kmh_to_mps(50), kmh_to_mps(90)
    frames = []
    for t, r in drive(lambda t: {"limit_mps": lo if t < 1 else hi}, 30, mode="limit", slider_cap_mps=SLIDER):
        frames.append((t, r.cap_mps))
    steps = [b[1] - a[1] for a, b in zip(frames, frames[1:])]
    assert max(steps) <= ss.RISE_MPS2 * DT + 1e-9
    reached = next(t for t, cap in frames if cap >= hi - 1e-9)
    # 11.1 m/s at 1 m/s per second: not before 11 s after the step at t=1.
    assert reached - 1 >= (hi - lo) / ss.RISE_MPS2 - DT
    assert reached - 1 <= (hi - lo) / ss.RISE_MPS2 + 2 * DT


def test_falling_limit_is_fast_but_bounded():
    lo, hi = kmh_to_mps(50), kmh_to_mps(90)
    frames = [
        (t, r.cap_mps)
        for t, r in drive(lambda t: {"limit_mps": hi if t < 1 else lo}, 30, mode="limit", slider_cap_mps=SLIDER)
    ]
    steps = [a[1] - b[1] for a, b in zip(frames, frames[1:])]
    assert max(steps) <= ss.FALL_MPS2 * DT + 1e-9
    reached = next(t for t, cap in frames if cap <= lo + 1e-9)
    assert reached - 1 <= 12
    assert reached - 1 >= (hi - lo) / ss.FALL_MPS2 - DT


def test_switching_to_manual_snaps_and_other_switches_keep_the_ramp():
    s = SetSpeed()
    for _ in range(40):
        s.update("limit", SLIDER, DT, limit_mps=kmh_to_mps(50))
    low = s.cap_mps
    r = s.update("cruise", SLIDER, DT, cruise_mps=kmh_to_mps(110), cruise_active=True)
    assert r.cap_mps == pytest.approx(low + ss.RISE_MPS2 * DT)
    r = s.update("manual", SLIDER, DT)
    assert r.cap_mps == SLIDER
    r = s.update("limit", SLIDER, DT, limit_mps=kmh_to_mps(50))
    assert r.cap_mps == pytest.approx(SLIDER - ss.FALL_MPS2 * DT)


def test_reset_makes_the_next_call_a_first_call():
    s = SetSpeed()
    s.update("limit", SLIDER, DT, limit_mps=kmh_to_mps(50))
    s.reset()
    assert s.cap_mps is None
    r = s.update("limit", SLIDER, DT, limit_mps=kmh_to_mps(90))
    assert r.cap_mps == pytest.approx(kmh_to_mps(90))


def test_scripted_drive_trace(capsys):
    """Limit zones 80 -> 50 -> 80 -> none, at 20 Hz; prints the compact trace."""
    zones = [(0, kmh_to_mps(80)), (20, kmh_to_mps(50)), (40, kmh_to_mps(80)), (70, 0.0)]

    def limit_at(t):
        return [v for start, v in zones if t >= start][-1]

    slider = kmh_to_mps(100)
    rows = {}
    for t, r in drive(lambda t: {"limit_mps": limit_at(t)}, 100, mode="limit", slider_cap_mps=slider):
        assert ss.MIN_CAP_MPS <= r.cap_mps <= slider
        if abs(t - round(t / 5) * 5) < DT / 2:
            rows[round(t)] = (limit_at(t), r)
    with capsys.disabled():
        print("\n t(s) limit  cap  reason")
        for t, (limit, r) in sorted(rows.items()):
            print(f"{t:4d} {ss.mps_to_kmh(limit):5.0f} {ss.mps_to_kmh(r.cap_mps):5.1f}  {r.reason}")
    assert ss.mps_to_kmh(rows[15][1].cap_mps) == pytest.approx(80)
    assert ss.mps_to_kmh(rows[25][1].cap_mps) == pytest.approx(50)  # down within 5 s
    assert ss.mps_to_kmh(rows[45][1].cap_mps) < 80  # still climbing 5 s after the step
    assert rows[65][1].cap_mps == pytest.approx(kmh_to_mps(80))
    assert rows[95][1].reason == "no limit: slider"
    assert rows[95][1].cap_mps == pytest.approx(slider)
