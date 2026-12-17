import pytest

from simsteer.app import blinker
from simsteer.app.blinker import (
    ARMED, BLOCKED, COOLDOWN, DISABLED, IDLE, REQUESTED, BlinkerLaneChange,
    hud_hint,
)
from simsteer.core.lane_change import ManualLaneChange

FAST = 60.0 / 3.6   # m/s, well above the 50 km/h gate
BASE = dict(engaged=True, calibrated=True, speed_mps=FAST, manual_override=False,
            lane_change_active=False, enabled=True)


def run(detector, t, left=False, right=False, **over):
    args = {**BASE, **over}
    return detector.update(t, blinker_left=left, blinker_right=right, **args)


def hold(detector, t0, duration, rate_hz, left=True, right=False, **over):
    """Tick a steady signal for duration seconds; return the decisions."""
    n = round(duration * rate_hz)
    return [run(detector, t0 + i / rate_hz, left, right, **over) for i in range(n + 1)]


def requests(decisions):
    return [d.requested_desire for d in decisions if d.requested_desire is not None]


def test_constants_match_manual_lane_change():
    assert blinker.DESIRE_LANE_CHANGE_LEFT == 3
    assert blinker.DESIRE_LANE_CHANGE_RIGHT == 4
    assert blinker.HOLD_S == 0.8
    assert blinker.MIN_SPEED_MPS == pytest.approx(50 / 3.6)


@pytest.mark.parametrize("rate", [20, 10])
def test_hold_is_exactly_point_eight_seconds(rate):
    d = BlinkerLaneChange()
    run(d, 0.0)  # signal seen off first
    decisions = hold(d, 1.0, 0.8, rate)
    assert [x.requested_desire for x in decisions[:-1]] == [None] * (len(decisions) - 1)
    assert decisions[-1].requested_desire == 3
    assert decisions[-1].state == REQUESTED


def test_hold_boundary_between_ticks():
    d = BlinkerLaneChange()
    run(d, 0.0)
    assert run(d, 1.0, left=True).state == ARMED
    assert run(d, 1.4, left=True).requested_desire is None
    assert run(d, 1.79, left=True).requested_desire is None
    assert run(d, 1.80, left=True).requested_desire == 3


@pytest.mark.parametrize("left,right,desire", [(True, False, 3), (False, True, 4)])
def test_left_right_mapping(left, right, desire):
    d = BlinkerLaneChange()
    run(d, 0.0)
    assert requests(hold(d, 1.0, 1.0, 20, left, right)) == [desire]


@pytest.mark.parametrize("over,reason", [
    (dict(enabled=False), "disabled"),
    (dict(engaged=False), "not engaged"),
    (dict(calibrated=False), "not calibrated"),
    (dict(speed_mps=49.9 / 3.6), "below speed gate"),
    (dict(speed_mps=float("nan")), "below speed gate"),
    (dict(manual_override=True), "manual override"),
    (dict(lane_change_active=True), "lane change active"),
])
def test_each_gate_blocks_the_request(over, reason):
    d = BlinkerLaneChange()
    run(d, 0.0, **over)
    decisions = hold(d, 1.0, 3.0, 20, **over)
    assert requests(decisions) == []
    assert decisions[-1].state in (BLOCKED, DISABLED)
    assert decisions[-1].reason == reason


def test_default_is_disabled():
    d = BlinkerLaneChange()
    args = {k: v for k, v in BASE.items() if k != "enabled"}
    out = [d.update(i / 20, blinker_left=True, blinker_right=False, **args)
           for i in range(100)]
    assert all(x.state == DISABLED and x.requested_desire is None for x in out)


def test_speed_exactly_at_gate_is_allowed():
    d = BlinkerLaneChange()
    run(d, 0.0, speed_mps=blinker.MIN_SPEED_MPS)
    assert requests(hold(d, 1.0, 1.0, 20, speed_mps=blinker.MIN_SPEED_MPS)) == [3]


def test_hazard_lights_ignored_and_reset():
    d = BlinkerLaneChange()
    run(d, 0.0)
    assert requests(hold(d, 1.0, 3.0, 20, left=True, right=True)) == []
    # Hazards dropping to a single signal is not a clean edge: needs an off first.
    assert requests(hold(d, 4.05, 3.0, 20, left=True)) == []
    run(d, 7.5)
    assert requests(hold(d, 8.0, 1.0, 20)) == [3]


def test_hazard_during_hold_cancels_it():
    d = BlinkerLaneChange()
    run(d, 0.0)
    run(d, 1.0, left=True)
    run(d, 1.4, left=True)
    assert run(d, 1.45, left=True, right=True).state == BLOCKED
    assert requests(hold(d, 1.5, 3.0, 20, left=True)) == []


@pytest.mark.parametrize("unreadable", [(None, False), (False, None), (None, None)])
def test_unreadable_signal_ignored_and_reset(unreadable):
    d = BlinkerLaneChange()
    run(d, 0.0)
    run(d, 1.0, left=True)
    out = d.update(1.4, blinker_left=unreadable[0], blinker_right=unreadable[1], **BASE)
    assert out.state == BLOCKED and out.reason == "signal unreadable"
    # Signal reads on again afterwards: the history is gone, no request.
    assert requests(hold(d, 1.45, 3.0, 20, left=True)) == []


def test_one_request_per_rising_edge_and_rearm_after_off():
    d = BlinkerLaneChange()
    run(d, 0.0)
    assert requests(hold(d, 1.0, 20.0, 20)) == [3]   # long hold: still one
    run(d, 21.5)                                      # signal off, cooldown long over
    assert requests(hold(d, 22.0, 1.0, 20)) == [3]    # next edge: one more


def test_cooldown_blocks_a_new_edge_then_expires():
    d = BlinkerLaneChange()
    run(d, 0.0)
    first = hold(d, 1.0, 1.0, 20)
    assert requests(first) == [3]
    request_t = 1.8
    run(d, 3.0)
    during = hold(d, 4.0, 2.0, 20)             # new edge 2.2 s after the request
    assert requests(during) == [] and during[-1].reason in ("cooldown", "wait for signal off")
    assert COOLDOWN in {x.state for x in during}
    run(d, request_t + blinker.COOLDOWN_S - 0.1)
    # Edge just before the cooldown ends is still refused...
    early = hold(d, request_t + blinker.COOLDOWN_S - 0.05, 1.5, 20)
    assert requests(early) == []
    run(d, request_t + blinker.COOLDOWN_S + 2.0)
    late = hold(d, request_t + blinker.COOLDOWN_S + 2.5, 1.0, 20)
    assert requests(late) == [3]


def test_cancel_during_hold():
    d = BlinkerLaneChange()
    run(d, 0.0)
    for t in (1.0, 1.25, 1.5, 1.7):
        assert run(d, t, left=True).requested_desire is None
    out = run(d, 1.75)
    assert out.state == IDLE and out.reason == "hold cancelled"
    # A fresh edge restarts the hold from zero.
    assert run(d, 2.0, left=True).state == ARMED
    assert run(d, 2.4, left=True).requested_desire is None
    assert run(d, 2.7, left=True).requested_desire is None
    assert run(d, 2.8, left=True).requested_desire == 3


@pytest.mark.parametrize("over", [dict(manual_override=True), dict(lane_change_active=True)])
def test_gate_closing_during_hold_cancels_until_signal_drops(over):
    d = BlinkerLaneChange()
    run(d, 0.0)
    run(d, 1.0, left=True)
    run(d, 1.5, left=True)
    run(d, 1.6, left=True, **over)
    assert requests(hold(d, 1.65, 3.0, 20, left=True)) == []   # gate open again, still dead
    run(d, 5.0)
    assert requests(hold(d, 5.5, 1.0, 20)) == [3]


def test_signal_on_before_gates_open_never_requests():
    """Roundabout signal still on when the speed rises past the gate."""
    d = BlinkerLaneChange()
    run(d, 0.0, speed_mps=8.0)
    low = hold(d, 1.0, 2.0, 20, speed_mps=8.0)
    high = hold(d, 3.05, 3.0, 20, speed_mps=FAST)
    assert requests(low + high) == []


def test_signal_already_on_at_start_never_requests():
    d = BlinkerLaneChange()
    assert requests(hold(d, 0.0, 3.0, 20)) == []


def test_left_to_right_swap_needs_an_off_first():
    d = BlinkerLaneChange()
    run(d, 0.0)
    run(d, 1.0, left=True)
    run(d, 1.5, left=True)
    assert requests(hold(d, 1.55, 3.0, 20, left=False, right=True)) == []


def test_tick_gap_restarts_the_hold():
    d = BlinkerLaneChange()
    run(d, 0.0)
    run(d, 1.0, left=True)
    assert run(d, 1.0 + 2 * blinker.MAX_TICK_GAP_S, left=True).requested_desire is None
    assert requests(hold(d, 3.0, 3.0, 20, left=True)) == []


def test_time_going_backwards_restarts():
    d = BlinkerLaneChange()
    run(d, 10.0)
    run(d, 10.5, left=True)
    assert run(d, 1.0, left=True).requested_desire is None


def test_disabling_resets_the_edge():
    d = BlinkerLaneChange()
    run(d, 0.0)
    run(d, 1.0, left=True)
    run(d, 1.5, left=True, enabled=False)
    assert requests(hold(d, 1.55, 3.0, 20, left=True)) == []


def test_hud_hint():
    assert hud_hint(ARMED) == "Lane change armed"
    assert hud_hint(REQUESTED) == "Lane change"
    for state in (DISABLED, IDLE, COOLDOWN, BLOCKED):
        assert hud_hint(state) is None


@pytest.mark.parametrize("desire", [3, 4])
def test_request_is_accepted_by_manual_lane_change_and_expires(desire):
    d = BlinkerLaneChange()
    change = ManualLaneChange()
    run(d, 0.0)
    got = None
    for i in range(21):
        t = 1.0 + i / 20
        out = run(d, t, left=desire == 3, right=desire == 4,
                  lane_change_active=change.active)
        if out.requested_desire is not None:
            got = out.requested_desire
            change.request(got, now=t, hold_s=2.5)
            request_t = t
    assert got == desire
    assert change.active and change.model_desire(None) == desire
    change.expire(request_t + 2.49)
    assert change.active
    change.expire(request_t + 2.5)
    assert not change.active and change.model_desire(None) is None


# -- scripted timelines -----------------------------------------------------

DT = 0.05  # 20 Hz


def timeline(events, seconds, speed_mps=FAST):
    """events: (t0, t1, kind) with kind left/right/hazard. Returns [(t, desire)]."""
    d = BlinkerLaneChange()
    change = ManualLaneChange()
    found = []
    for i in range(int(seconds / DT) + 1):
        t = round(i * DT, 6)
        left = right = False
        for t0, t1, kind in events:
            if t0 <= t < t1:
                left = kind in ("left", "hazard")
                right = kind in ("right", "hazard")
        change.expire(t)
        out = d.update(t, blinker_left=left, blinker_right=right, speed_mps=speed_mps,
                       **{k: v for k, v in BASE.items() if k != "speed_mps"
                          and k != "lane_change_active"},
                       lane_change_active=change.active)
        if out.requested_desire is not None:
            change.request(out.requested_desire, t, 2.5)
            found.append((t, out.requested_desire))
    return found


def test_five_minute_timeline_five_genuine_and_twenty_false():
    genuine = [  # (start, signal-on duration, kind); the signal drops after the move
        (10.0, 3.0, "left"), (60.0, 3.5, "right"), (120.0, 3.0, "left"),
        (190.0, 3.0, "right"), (250.0, 3.0, "left"),
    ]
    events = [(t, t + dur, kind) for t, dur, kind in genuine]
    false = (
        # 10 short flicks at motorway speed: a turn signal tapped and dropped.
        [(30.0 + 5.0 * i, 30.0 + 5.0 * i + 0.2 + 0.05 * i, "left" if i % 2 else "right")
         for i in range(5)]                                          # 0.20-0.40 s
        + [(80.0 + 4.0 * i, 80.0 + 4.0 * i + 0.5 + 0.05 * i, "right" if i % 2 else "left")
           for i in range(5)]                                        # 0.50-0.70 s
        # 5 hazard events at speed.
        + [(140.0 + 8.0 * i, 140.0 + 8.0 * i + 4.0, "hazard") for i in range(5)]
        # 5 flicks just under the hold (0.75 s).
        + [(205.0 + 6.0 * i, 205.0 + 6.0 * i + 0.75, "right" if i % 2 else "left")
           for i in range(5)]
    )
    assert len(false) == 20
    assert len(events) + len(false) == 25
    events += false
    out = timeline(events, 300.0)
    assert [t for t, _ in out] == pytest.approx([t + 0.8 for t, _, _ in events[:5]], abs=0.06)
    assert [desire for _, desire in out] == [3, 4, 3, 4, 3]


def test_junction_signals_below_the_speed_gate_yield_no_requests():
    events = [(10.0 + 20.0 * i, 13.0 + 20.0 * i, "left" if i % 2 else "right")
              for i in range(5)]
    assert timeline(events, 120.0, speed_mps=25.0 / 3.6) == []


def test_roundabout_at_30_kmh_yields_no_requests():
    events = [(5.0, 11.0, "right"), (30.0, 36.0, "right"), (60.0, 66.0, "left"),
              (90.0, 96.0, "right")]
    assert timeline(events, 120.0, speed_mps=30.0 / 3.6) == []


def test_roundabout_exit_with_speed_rising_past_the_gate_yields_no_requests():
    d = BlinkerLaneChange()
    got = []
    for i in range(int(30.0 / DT)):
        t = i * DT
        speed = 8.0 if t < 8.0 else FAST   # accelerates away while still signalling
        sig = 5.0 <= t < 15.0
        got.append(d.update(t, blinker_left=False, blinker_right=sig, speed_mps=speed,
                            **{k: v for k, v in BASE.items() if k != "speed_mps"}))
    assert requests(got) == []
