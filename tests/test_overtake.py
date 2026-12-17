"""Scripted-timeline tests for the overtake coach state machine."""

import random

import pytest

from simsteer.app import overtake as ov
from simsteer.app.overtake import OvertakeCoach, OvertakeState as S

DT = 0.1
CAP = 25.0          # 90 km/h
SPEED = 22.2        # 80 km/h, once the truck accelerates to pass
LEAD_V = 17.2       # 62 km/h
LEAD_X = 40.0
FOLLOW_SPEED = 18.2  # following steadily behind the lead


class Drive:
    """Steps a coach with a fixed tick; keyword overrides apply per call."""

    def __init__(self, coach=None, dt=DT, **base):
        self.coach = coach or OvertakeCoach()
        self.t = 0.0
        self.dt = dt
        self.base = dict(engaged=True, speed_mps=FOLLOW_SPEED, lead_prob=0.95,
                         lead_x=LEAD_X, lead_v=LEAD_V, set_cap_mps=CAP)
        self.base.update(base)
        self.last = None

    def step(self, **kw):
        args = {**self.base, **kw}
        self.last = self.coach.update(t=self.t, dt=self.dt, **args)
        self.t += self.dt
        return self.last

    def run(self, seconds, **kw):
        return [self.step(**kw) for _ in range(round(seconds / self.dt))]

    def until(self, state, limit_s=200.0, **kw):
        """Step until `state` is reported; returns the tick time."""
        for _ in range(round(limit_s / self.dt)):
            out = self.step(**kw)
            if out.state is state:
                return self.t - self.dt
        raise AssertionError(f"never reached {state}, at {self.last.state}")

    def to_suggesting(self, **kw):
        self.until(S.SUGGESTING, **kw)
        return self

    def to_passed_wait(self):
        self.to_suggesting()
        out = self.step(confirm_request="left")
        assert out.requested_direction == "left"
        self.base["speed_mps"] = SPEED       # the truck pulls out and gains
        self.run(0.5, lane_change_active=True)
        out = self.step(lane_change_active=False)
        assert out.state is S.PASSED_WAIT
        return self


def no_lead(**kw):
    return dict(lead_prob=0.0, lead_x=None, lead_v=None, **kw)


def prompts(outputs):
    return [o for o in outputs if o.prompt]


# ----- no false prompts -----

def test_empty_road_five_minutes_has_no_prompt():
    d = Drive(**no_lead())
    outs = d.run(300)
    assert not prompts(outs)
    assert {o.state for o in outs} == {S.IDLE}


def test_low_probability_lead_is_never_suggested():
    d = Drive(lead_prob=0.84)
    outs = d.run(300)
    assert not prompts(outs)
    assert {o.state for o in outs} == {S.IDLE}


def test_probability_just_at_threshold_counts():
    d = Drive(lead_prob=ov.LEAD_MIN_PROB)
    assert d.until(S.SUGGESTING, 40) == pytest.approx(30.0)


def test_no_suggestion_at_low_speed_or_standstill():
    for speed, lead_v in ((0.0, 0.0), (8.0, 6.0), (ov.MIN_SPEED_MPS - 0.1, 10.0)):
        d = Drive(speed_mps=speed, lead_v=lead_v)
        outs = d.run(120)
        assert not prompts(outs), speed
        assert {o.state for o in outs} == {S.IDLE}


def test_no_suggestion_when_lead_is_as_fast_as_the_cap():
    for lead_v in (CAP, CAP - ov.SLOW_MARGIN_MPS + 0.1):
        d = Drive(speed_mps=lead_v, lead_v=lead_v)
        outs = d.run(120)
        assert not prompts(outs), lead_v
        assert {o.state for o in outs} == {S.IDLE}


def test_lead_just_below_the_margin_is_suggested():
    lead_v = CAP - ov.SLOW_MARGIN_MPS
    d = Drive(speed_mps=lead_v, lead_v=lead_v)
    assert d.until(S.SUGGESTING, 40) == pytest.approx(30.0)


def test_unknown_cap_never_suggests():
    d = Drive(set_cap_mps=None)
    assert not prompts(d.run(120))


def test_stopped_or_distant_lead_is_not_an_overtake():
    for kw in (dict(lead_v=0.5, speed_mps=15.0), dict(lead_x=ov.MAX_LEAD_GAP_M + 1),
               dict(lead_x=float("inf")), dict(lead_x=-5.0)):
        d = Drive(**kw)
        assert not prompts(d.run(120)), kw


def test_fast_closing_is_not_following():
    d = Drive(speed_mps=LEAD_V + ov.MAX_CLOSING_MPS + 1)
    assert not prompts(d.run(120))


def test_lead_with_unknown_speed_is_ignored():
    d = Drive(lead_v=None)
    assert not prompts(d.run(120))


# ----- suggestion timing, expiry, cooldown -----

def test_suggestion_at_exactly_the_configured_time():
    d = Drive()
    outs = d.run(40)
    first = next(i for i, o in enumerate(outs) if o.state is S.SUGGESTING)
    assert first * DT == pytest.approx(30.0)
    assert outs[first - 1].state is S.FOLLOWING
    assert outs[first].prompt == "Slow lead 62 km/h: pass left?"
    assert outs[first].requested_direction is None


def test_suggest_after_is_configurable():
    d = Drive(OvertakeCoach(suggest_after_s=12.0))
    assert d.until(S.SUGGESTING) == pytest.approx(12.0)


def test_prompt_stays_stable_while_suggesting():
    d = Drive().to_suggesting()
    texts = {o.prompt for o in d.run(5, lead_v=LEAD_V + 0.7)}
    assert texts == {"Slow lead 62 km/h: pass left?"}


def test_suggestion_expires_then_cooldown_blocks_a_new_one():
    d = Drive()
    t0 = d.until(S.SUGGESTING)
    outs = d.run(ov.SUGGEST_TIMEOUT_S)
    expired = next(o for o in outs if o.state is not S.SUGGESTING)
    assert expired.state is S.IDLE and expired.prompt == ""
    assert expired.reason == "suggestion expired"
    t_expire = t0 + ov.SUGGEST_TIMEOUT_S
    # Following resumes, but no prompt until the cooldown has elapsed.
    quiet = d.run(t_expire + ov.SUGGEST_COOLDOWN_S - d.t - 0.5)
    assert not prompts(quiet)
    assert d.until(S.SUGGESTING, 5) == pytest.approx(
        t_expire + ov.SUGGEST_COOLDOWN_S, abs=DT)


def test_lead_gone_while_suggesting_withdraws_the_prompt():
    d = Drive().to_suggesting()
    outs = d.run(2, **no_lead())
    assert outs[-1].state is S.IDLE and outs[-1].prompt == ""
    # Withdrawal is not an expiry: no cooldown.
    assert d.until(S.SUGGESTING, 40) == pytest.approx(d.t - DT, abs=0.2)


def test_lead_speeding_up_withdraws_the_prompt():
    d = Drive().to_suggesting()
    outs = d.run(2, lead_v=CAP)
    assert outs[-1].state is S.IDLE and outs[-1].prompt == ""


# ----- confirm handling -----

@pytest.mark.parametrize("side", ["left", "right"])
def test_confirm_is_ignored_when_not_suggesting(side):
    d = Drive()
    for _ in range(3):
        out = d.step(confirm_request=side)
        assert out.requested_direction is None
        assert out.state in (S.IDLE, S.FOLLOWING)
    d.run(10)
    out = d.step(confirm_request=side)
    assert out.state is S.FOLLOWING and out.requested_direction is None
    assert out.reason == "confirm ignored"
    # Also on an empty road.
    e = Drive(**no_lead())
    assert e.step(confirm_request=side).requested_direction is None


def test_confirm_in_the_wrong_direction_is_ignored():
    d = Drive().to_suggesting()
    out = d.step(confirm_request="right")
    assert out.state is S.SUGGESTING and out.requested_direction is None
    assert out.prompt


def test_confirm_requests_exactly_one_lane_change():
    d = Drive().to_suggesting()
    out = d.step(confirm_request="left")
    assert out.state is S.PASSING
    assert out.requested_direction == "left" and out.prompt == ""
    for o in d.run(1, confirm_request="left", lane_change_active=True):
        assert o.requested_direction is None


def test_confirm_after_expiry_is_ignored():
    d = Drive()
    d.until(S.SUGGESTING)
    d.run(ov.SUGGEST_TIMEOUT_S - DT)
    out = d.step(confirm_request="left")
    assert out.state is S.IDLE and out.requested_direction is None


def test_invalid_inputs_raise():
    d = Drive()
    with pytest.raises(ValueError):
        d.step(confirm_request="up")
    with pytest.raises(ValueError):
        d.step(driving_side="middle")
    with pytest.raises(ValueError):
        OvertakeCoach(units="knots")


# ----- passing and returning -----

def test_passing_waits_for_the_lane_change_to_finish():
    d = Drive().to_suggesting()
    d.step(confirm_request="left")
    assert {o.state for o in d.run(1.0, lane_change_active=False)} == {S.PASSING}
    assert {o.state for o in d.run(1.0, lane_change_active=True)} == {S.PASSING}
    assert d.step(lane_change_active=False).state is S.PASSED_WAIT


def test_lane_change_that_never_starts_times_out_with_cooldown():
    d = Drive().to_suggesting()
    d.step(confirm_request="left")
    outs = d.run(ov.PASS_START_TIMEOUT_S + 0.5)
    assert any(o.reason == "lane change did not complete" for o in outs)
    assert d.coach.state is not S.PASSING
    # Cooldown applies: following again for 30 s does not prompt at once.
    assert not prompts(d.run(35))


def test_stuck_lane_change_is_bounded():
    d = Drive().to_suggesting()
    d.step(confirm_request="left")
    outs = d.run(ov.PASSING_MAX_S + 1, lane_change_active=True)
    assert outs[-1].state is S.IDLE


def test_return_prompt_needs_distance_and_no_lead_ahead():
    d = Drive().to_passed_wait()
    # Lead lost at once, but we are only just beside it: no prompt yet.
    outs = d.run(ov.LEAD_GONE_S + 2.0, **no_lead())
    assert {o.state for o in outs} == {S.PASSED_WAIT}
    # Keep driving faster than the lead until the gap plus clearance is gained.
    need = (LEAD_X + ov.RETURN_CLEARANCE_M) / (SPEED - LEAD_V)
    outs = d.run(need + 1.0, **no_lead())
    assert outs[-1].state is S.RETURN_SUGGESTING
    assert outs[-1].prompt == "Return right?"


def test_return_prompt_waits_while_another_lead_is_ahead():
    d = Drive().to_passed_wait()
    outs = d.run(30.0, lead_x=60.0, lead_v=24.0)
    assert {o.state for o in outs} == {S.PASSED_WAIT}


def test_lead_seen_behind_counts_as_gone():
    d = Drive().to_passed_wait()
    outs = d.run(15.0, lead_x=-8.0)
    assert outs[-1].state is S.RETURN_SUGGESTING


def test_pass_that_never_clears_is_abandoned_without_prompt():
    d = Drive().to_passed_wait()
    outs = d.run(ov.PASSED_WAIT_MAX_S + 1, speed_mps=LEAD_V, **no_lead())
    assert outs[-1].state is S.IDLE
    assert not prompts(outs)


def _to_return(d):
    d.to_passed_wait()
    d.until(S.RETURN_SUGGESTING, **no_lead())
    return d


def test_return_confirm_requests_the_opposite_direction():
    d = _to_return(Drive())
    assert d.step(confirm_request="left").requested_direction is None
    out = d.step(confirm_request="right")
    assert out.requested_direction == "right" and out.state is S.IDLE


def test_return_without_auto_return_never_acts_alone():
    d = _to_return(Drive())
    outs = d.run(ov.RETURN_TIMEOUT_S + 1, **no_lead())
    assert all(o.requested_direction is None for o in outs)
    assert outs[-1].state is S.IDLE
    assert any(o.reason == "return expired" for o in outs)
    assert outs[0].prompt == "Return right?"


def test_auto_return_requests_after_the_delay():
    d = _to_return(Drive(OvertakeCoach(auto_return=True)))
    outs = d.run(ov.AUTO_RETURN_DELAY_S + 1, **no_lead())
    requests = [o for o in outs if o.requested_direction]
    assert len(requests) == 1 and requests[0].requested_direction == "right"
    assert requests[0].reason == "auto return"
    assert requests[0].state is S.IDLE


def test_auto_return_does_not_affect_the_pass_leg():
    d = Drive(OvertakeCoach(auto_return=True))
    outs = d.run(ov.SUGGEST_TIMEOUT_S + 40)
    assert all(o.requested_direction is None for o in outs)


def test_lane_change_by_someone_else_resets_the_return_prompt():
    d = _to_return(Drive())
    assert d.step(lane_change_active=True, **no_lead()).state is S.IDLE


# ----- left-hand traffic mirrors the directions -----

def test_left_hand_traffic_passes_right_and_returns_left():
    d = Drive(driving_side="left")
    d.to_suggesting()
    assert d.last.prompt == "Slow lead 62 km/h: pass right?"
    assert d.step(confirm_request="left").requested_direction is None
    assert d.step(confirm_request="right").requested_direction == "right"
    d.base["speed_mps"] = SPEED
    d.run(0.5, lane_change_active=True)
    d.step(lane_change_active=False)
    d.until(S.RETURN_SUGGESTING, **no_lead())
    assert d.last.prompt == "Return left?"
    assert d.step(confirm_request="left").requested_direction == "left"


def test_desire_mapping_matches_lane_change():
    assert ov.lane_change_desire("left") == 3
    assert ov.lane_change_desire("right") == 4
    assert ov.pass_direction("right") == "left"
    assert ov.pass_direction("left") == "right"


# ----- resets -----

@pytest.mark.parametrize("reset_kw, reason", [
    (dict(engaged=False), "disengaged"),
    (dict(manual_override=True), "manual override"),
])
@pytest.mark.parametrize("stage", ["following", "suggesting", "passing",
                                   "passed_wait", "return"])
def test_override_and_disengage_reset_from_every_state(stage, reset_kw, reason):
    d = Drive()
    if stage == "following":
        d.run(5)
    elif stage == "suggesting":
        d.to_suggesting()
    elif stage == "passing":
        d.to_suggesting()
        d.step(confirm_request="left")
    elif stage == "passed_wait":
        d.to_passed_wait()
    else:
        _to_return(d)
    out = d.step(**reset_kw)
    assert out.state is S.IDLE and out.prompt == "" and out.reason == reason
    assert out.requested_direction is None
    assert d.coach.state is S.IDLE


def test_reset_restarts_the_follow_timer():
    d = Drive()
    d.run(20)
    d.step(manual_override=True)
    t_back = d.t
    assert d.until(S.SUGGESTING) == pytest.approx(t_back + 30.0, abs=0.25)


def test_a_confirm_cannot_slip_through_an_override():
    d = Drive().to_suggesting()
    out = d.step(manual_override=True, confirm_request="left")
    assert out.requested_direction is None and out.state is S.IDLE


def test_lane_change_from_another_source_resets_following():
    d = Drive()
    d.run(20)
    assert d.step(lane_change_active=True).state is S.IDLE
    d.run(5, lane_change_active=True)
    assert d.until(S.SUGGESTING) == pytest.approx(d.t - DT, abs=0.2)


# ----- phantom leads -----

def test_short_dropout_keeps_following_and_freezes_the_timer():
    d = Drive()
    d.run(10)
    outs = d.run(0.5, **no_lead())
    assert {o.state for o in outs} == {S.FOLLOWING}
    # The half second without a lead does not count towards the 30 s.
    assert d.until(S.SUGGESTING) == pytest.approx(30.5, abs=0.15)


def test_long_dropout_resets_to_idle():
    d = Drive()
    d.run(10)
    outs = d.run(1.5, **no_lead())
    assert outs[-1].state is S.IDLE
    # A full new 30 s is needed from when the lead returns at t = 11.5.
    assert d.until(S.SUGGESTING) == pytest.approx(11.5 + 30.0, abs=0.15)


def test_one_second_gap_is_not_tolerated():
    d = Drive()
    d.run(10)
    assert d.run(ov.LEAD_DROPOUT_S, **no_lead())[-1].state is S.IDLE


def test_dropout_while_suggesting_is_tolerated_briefly():
    d = Drive().to_suggesting()
    outs = d.run(0.5, **no_lead())
    assert {o.state for o in outs} == {S.SUGGESTING}
    assert d.run(1.0, **no_lead())[-1].state is S.IDLE


def test_probability_flicker_below_threshold_counts_as_dropout():
    d = Drive()
    d.run(10)
    assert d.run(1.5, lead_prob=0.8)[-1].state is S.IDLE


# ----- prompt text -----

def test_prompt_text_units_and_directions():
    assert ov.prompt_text(S.SUGGESTING, 17.2, "kmh") == "Slow lead 62 km/h: pass left?"
    assert ov.prompt_text(S.SUGGESTING, 17.2, "mph") == "Slow lead 38 mph: pass left?"
    assert (ov.prompt_text(S.SUGGESTING, 17.2, "kmh", "right")
            == "Slow lead 62 km/h: pass right?")
    assert ov.prompt_text(S.RETURN_SUGGESTING, None, "kmh") == "Return right?"
    assert ov.prompt_text(S.RETURN_SUGGESTING, None, "kmh", "right") == "Return left?"
    for state in (S.IDLE, S.FOLLOWING, S.PASSING, S.PASSED_WAIT):
        assert ov.prompt_text(state, 17.2, "kmh") == ""
    with pytest.raises(ValueError):
        ov.prompt_text(S.SUGGESTING, 17.2, "knots")


def test_mph_coach_prompts_in_mph():
    d = Drive(OvertakeCoach(units="mph"))
    d.to_suggesting()
    assert d.last.prompt == "Slow lead 38 mph: pass left?"


# ----- false-prompt rate -----

def noise_timeline(seed, hours=1.0, dt=0.1, real_lead=None):
    """Per-tick kwargs for an empty road with phantom-lead spikes.

    Spikes (confident, slow-looking leads) arrive about every 20 s and last
    0.1 to 3 s, some in short bursts with sub-second gaps; speed wanders
    around 80 km/h with the cap at 90. `real_lead=(start_s, end_s)` adds a
    genuine slow lead as a positive control.
    """
    rng = random.Random(seed)
    n = round(hours * 3600 / dt)
    spike_until = -1.0
    burst_left = 0
    for i in range(n):
        t = i * dt
        if t >= spike_until and rng.random() < dt / 20.0:
            spike_until = t + rng.uniform(0.1, 3.0)
            burst_left = rng.choice((0, 0, 1, 2, 4))
        elif t >= spike_until and burst_left and rng.random() < 0.5:
            spike_until = t + rng.uniform(0.1, 0.8)
            burst_left -= 1
        speed = 22.2 + 2.0 * rng.uniform(-1, 1)
        if real_lead and real_lead[0] <= t < real_lead[1]:
            yield dict(speed_mps=LEAD_V + 1.0, lead_prob=0.97, lead_x=35.0,
                       lead_v=LEAD_V, set_cap_mps=CAP)
        elif t < spike_until:
            yield dict(speed_mps=speed, lead_prob=rng.uniform(0.86, 0.99),
                       lead_x=rng.uniform(15.0, 70.0),
                       lead_v=rng.uniform(5.0, 19.0), set_cap_mps=CAP)
        else:
            yield dict(speed_mps=speed, lead_prob=rng.uniform(0.0, 0.5),
                       lead_x=rng.uniform(5.0, 100.0),
                       lead_v=rng.uniform(0.0, 25.0), set_cap_mps=CAP)


def count_prompts(timeline, dt=0.1):
    coach = OvertakeCoach()
    shown = 0
    previous = False
    for i, kw in enumerate(timeline):
        out = coach.update(t=i * dt, dt=dt, engaged=True, **kw)
        assert out.requested_direction is None
        now = bool(out.prompt)
        shown += now and not previous
        previous = now
    return shown


@pytest.mark.parametrize("seed", range(5))
def test_phantom_spikes_on_an_empty_road_give_no_prompt_in_an_hour(seed):
    assert count_prompts(noise_timeline(seed)) == 0


def test_noise_timeline_positive_control_prompts_for_a_real_lead():
    timeline = noise_timeline(1, hours=0.2, real_lead=(300.0, 400.0))
    assert count_prompts(timeline) == 1
