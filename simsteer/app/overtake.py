"""Overtake coach: suggest passing a slow lead, then suggest returning.

Pure state machine on plain values; it reads nothing and writes no
throttle, brake or steering. A human always confirms, because the model
has no adjacent-lane or blind-spot information. The coach never starts a
lane change on its own; the only exception is the optional auto-return
for the return leg (off by default).

    IDLE -> FOLLOWING -> SUGGESTING -> PASSING -> PASSED_WAIT
         -> RETURN_SUGGESTING -> IDLE

Per tick the caller passes the decoded lead (probability, x, v), the
truck speed and the current speed cap, and gets back an
`OvertakeOutput`: the state, the HUD prompt (or ""), and a requested
lane-change direction on the one tick a request should be issued.

Mapping for the caller (lane_change.py is not touched here):
`requested_direction` "left" -> `ManualLaneChange.request(3, ...)` and
"right" -> `ManualLaneChange.request(4, ...)`; `lane_change_desire()`
returns that index. The caller feeds `ManualLaneChange.active` back in
as `lane_change_active`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

# Lead presence must clear this probability. Stricter than the lead-
# following controller's `lead_min_prob` (0.7): following a phantom only
# costs a little speed, suggesting a lane change on one is a nuisance.
LEAD_MIN_PROB = 0.85

# Seconds of continuous following before a pass is suggested.
SUGGEST_AFTER_S = 30.0

# Never suggest below this speed (about 50 km/h): town, junctions,
# queues and standstill are not overtaking situations.
MIN_SPEED_MPS = 13.9

# A lead this slow (about 11 km/h) is a queue or a red light, not a slow
# vehicle to pass.
MIN_LEAD_SPEED_MPS = 3.0

# The lead only counts as "slow" when it is at least this far below the
# speed cap (about 11 km/h); a lead as fast as the cap costs us nothing.
SLOW_MARGIN_MPS = 3.0

# We must be following, not closing in: speed minus lead speed above this
# means the lead is being caught up with (braking, not following).
MAX_CLOSING_MPS = 3.0

# A lead further than this is not in the way yet.
MAX_LEAD_GAP_M = 80.0

# Phantom leads: conditions may drop out for less than this and keep the
# state and timer; a longer gap resets to IDLE.
LEAD_DROPOUT_S = 1.0

# A shown suggestion expires after this long without a confirm, and no
# new suggestion follows for the cooldown.
SUGGEST_TIMEOUT_S = 10.0
SUGGEST_COOLDOWN_S = 60.0

# After the request the lane change must start within this long, and
# the whole PASSING phase is bounded (the request hold is 2.5 s).
PASS_START_TIMEOUT_S = 3.0
PASSING_MAX_S = 20.0

# The "Return" prompt needs the truck to have gained the original gap plus
# this clearance on the lead (a truck length and a margin) and then no
# lead ahead for LEAD_GONE_S. A lead seen behind (x < 0) counts as gone.
RETURN_CLEARANCE_M = 30.0
LEAD_GONE_S = 3.0

# Give up waiting for the pass to complete (never reached the clearance,
# or another vehicle keeps a lead ahead in the new lane).
PASSED_WAIT_MAX_S = 60.0

# The return prompt expires; with auto-return the request goes out after
# the delay instead.
RETURN_TIMEOUT_S = 15.0
AUTO_RETURN_DELAY_S = 3.0

_KMH_PER_MPS = 3.6
_MPH_PER_MPS = 2.23694
_EPS = 1e-6

# openpilot desire indices, as in lane_change.ManualLaneChange.
_DESIRE = {"left": 3, "right": 4}


class OvertakeState(Enum):
    IDLE = "idle"
    FOLLOWING = "following"
    SUGGESTING = "suggesting"
    PASSING = "passing"
    PASSED_WAIT = "passed_wait"
    RETURN_SUGGESTING = "return_suggesting"


@dataclass(frozen=True)
class OvertakeOutput:
    state: OvertakeState
    prompt: str = ""
    requested_direction: str | None = None  # "left" | "right", one tick only
    reason: str = ""


def lane_change_desire(direction: str) -> int:
    """Desire index for `ManualLaneChange.request` (3 = left, 4 = right)."""
    return _DESIRE[direction]


def pass_direction(driving_side: str) -> str:
    """Pass on the fast side: left in right-hand traffic and vice versa."""
    if driving_side == "right":
        return "left"
    if driving_side == "left":
        return "right"
    raise ValueError(f"driving_side must be 'right' or 'left': {driving_side!r}")


def _opposite(direction: str) -> str:
    return "right" if direction == "left" else "left"


def prompt_text(state: OvertakeState, lead_v_mps: float | None,
                units: str = "kmh", pass_dir: str = "left") -> str:
    """HUD prompt for `state`; "" when the state asks nothing."""
    if state is OvertakeState.SUGGESTING:
        if units == "kmh":
            speed = f"{round(lead_v_mps * _KMH_PER_MPS)} km/h"
        elif units == "mph":
            speed = f"{round(lead_v_mps * _MPH_PER_MPS)} mph"
        else:
            raise ValueError(f"units must be 'kmh' or 'mph': {units!r}")
        return f"Slow lead {speed}: pass {pass_dir}?"
    if state is OvertakeState.RETURN_SUGGESTING:
        return f"Return {_opposite(pass_dir)}?"
    return ""


class OvertakeCoach:
    def __init__(self, suggest_after_s: float = SUGGEST_AFTER_S,
                 auto_return: bool = False, units: str = "kmh") -> None:
        if units not in ("kmh", "mph"):
            raise ValueError(f"units must be 'kmh' or 'mph': {units!r}")
        self.suggest_after_s = suggest_after_s
        self.auto_return = auto_return
        self.units = units
        self._cooldown_until = float("-inf")
        self.reset()

    @property
    def state(self) -> OvertakeState:
        return self._state

    def reset(self) -> None:
        """Back to IDLE; the suggestion cooldown is kept."""
        self._state = OvertakeState.IDLE
        self._follow_s = 0.0
        self._gap_s = 0.0
        self._state_t = 0.0
        self._lead_v = 0.0
        self._lead_x = 0.0
        self._prompt_v = 0.0
        self._lc_seen = False
        self._gained_m = 0.0
        self._gone_s = 0.0

    def update(self, *, t: float, dt: float, engaged: bool, speed_mps: float,
               lead_prob: float, lead_x: float | None, lead_v: float | None,
               set_cap_mps: float | None, lane_change_active: bool = False,
               manual_override: bool = False, driving_side: str = "right",
               confirm_request: str | None = None) -> OvertakeOutput:
        pass_dir = pass_direction(driving_side)
        if confirm_request not in (None, "left", "right"):
            raise ValueError(f"confirm_request: {confirm_request!r}")
        dt = max(dt, 0.0)
        if not engaged:
            return self._abort("disengaged")
        if manual_override:
            return self._abort("manual override")

        ok = self._lead_ok(speed_mps, lead_prob, lead_x, lead_v, set_cap_mps)
        state = self._state
        confirm = confirm_request
        if state is OvertakeState.IDLE:
            out = self._idle(lane_change_active, ok, t, lead_x, lead_v)
        elif state is OvertakeState.FOLLOWING:
            out = self._following(t, dt, lane_change_active, ok, pass_dir,
                                  lead_x, lead_v)
        elif state is OvertakeState.SUGGESTING:
            out = self._suggesting(t, dt, lane_change_active, confirm,
                                   pass_dir, ok, lead_x, lead_v)
        elif state is OvertakeState.PASSING:
            out = self._passing(t, dt, speed_mps, lane_change_active)
        elif state is OvertakeState.PASSED_WAIT:
            out = self._passed_wait(t, dt, speed_mps, lane_change_active,
                                    pass_dir, lead_prob, lead_x, lead_v)
        else:
            out = self._return_suggesting(t, lane_change_active, confirm,
                                          pass_dir)
        if (confirm is not None and out.requested_direction is None
                and not out.reason):
            out = replace(out, reason="confirm ignored")
        return out

    # ----- conditions -----

    @staticmethod
    def _lead_ok(speed_mps, lead_prob, lead_x, lead_v, set_cap_mps) -> bool:
        """A confident, slow lead that we are following at a steady gap."""
        if set_cap_mps is None or lead_x is None or lead_v is None:
            return False
        return (lead_prob >= LEAD_MIN_PROB
                and 0.0 < lead_x <= MAX_LEAD_GAP_M
                and speed_mps >= MIN_SPEED_MPS
                and lead_v >= MIN_LEAD_SPEED_MPS
                and lead_v <= set_cap_mps - SLOW_MARGIN_MPS
                and speed_mps - lead_v <= MAX_CLOSING_MPS)

    # ----- states -----

    def _go(self, state: OvertakeState, t: float) -> None:
        self._state = state
        self._state_t = t

    def _out(self, prompt: str = "", direction: str | None = None,
             reason: str = "") -> OvertakeOutput:
        return OvertakeOutput(self._state, prompt, direction, reason)

    def _abort(self, reason: str) -> OvertakeOutput:
        self.reset()
        return self._out(reason=reason)

    def _idle(self, lc_active, ok, t, lead_x, lead_v) -> OvertakeOutput:
        if ok and not lc_active:
            self._go(OvertakeState.FOLLOWING, t)
            self._follow_s = 0.0
            self._gap_s = 0.0
            self._note_lead(lead_x, lead_v)
            return self._out(reason="lead following")
        return self._out()

    def _following(self, t, dt, lc_active, ok, pass_dir, lead_x,
                   lead_v) -> OvertakeOutput:
        if lc_active:
            return self._abort("lane change in progress")
        if not self._tolerate(ok, dt):
            return self._abort("lead lost")
        if ok:
            self._follow_s += dt
            self._note_lead(lead_x, lead_v)
            if (self._follow_s >= self.suggest_after_s - _EPS
                    and t >= self._cooldown_until):
                self._go(OvertakeState.SUGGESTING, t)
                self._prompt_v = self._lead_v
                return self._out(self._prompt(pass_dir), reason="slow lead")
        return self._out()

    def _suggesting(self, t, dt, lc_active, confirm, pass_dir, ok, lead_x,
                    lead_v) -> OvertakeOutput:
        if lc_active:
            return self._abort("lane change in progress")
        if t - self._state_t >= SUGGEST_TIMEOUT_S - _EPS:
            self._cooldown_until = t + SUGGEST_COOLDOWN_S
            self.reset()
            return self._out(reason="suggestion expired")
        if confirm == pass_dir:
            self._go(OvertakeState.PASSING, t)
            self._lc_seen = False
            self._gained_m = 0.0
            return self._out(direction=pass_dir, reason="confirmed")
        if not self._tolerate(ok, dt):
            return self._abort("lead lost")
        if ok:
            self._note_lead(lead_x, lead_v)
        return self._out(self._prompt(pass_dir))

    def _passing(self, t, dt, speed_mps, lc_active) -> OvertakeOutput:
        self._gained_m += max(speed_mps - self._lead_v, 0.0) * dt
        if lc_active:
            self._lc_seen = True
        elif self._lc_seen:
            self._go(OvertakeState.PASSED_WAIT, t)
            self._gone_s = 0.0
            return self._out(reason="lane change done")
        waited = t - self._state_t
        if waited >= PASSING_MAX_S - _EPS or (
                not self._lc_seen and waited >= PASS_START_TIMEOUT_S - _EPS):
            self._cooldown_until = t + SUGGEST_COOLDOWN_S
            self.reset()
            return self._out(reason="lane change did not complete")
        return self._out()

    def _passed_wait(self, t, dt, speed_mps, lc_active, pass_dir, lead_prob,
                     lead_x, lead_v) -> OvertakeOutput:
        if lc_active:
            return self._abort("lane change in progress")
        self._gained_m += max(speed_mps - self._lead_v, 0.0) * dt
        ahead = (lead_prob >= LEAD_MIN_PROB and lead_x is not None
                 and lead_v is not None and lead_x > 0.0)
        behind = (lead_prob >= LEAD_MIN_PROB and lead_x is not None
                  and lead_x < 0.0)
        if behind:
            self._gone_s = LEAD_GONE_S
        elif ahead:
            self._gone_s = 0.0
        else:
            self._gone_s += dt
        if (self._gained_m >= self._lead_x + RETURN_CLEARANCE_M
                and self._gone_s >= LEAD_GONE_S - _EPS):
            self._go(OvertakeState.RETURN_SUGGESTING, t)
            return self._out(self._prompt(pass_dir), reason="lead passed")
        if t - self._state_t >= PASSED_WAIT_MAX_S - _EPS:
            return self._abort("pass abandoned")
        return self._out()

    def _return_suggesting(self, t, lc_active, confirm,
                           pass_dir) -> OvertakeOutput:
        if lc_active:
            return self._abort("lane change in progress")
        back = _opposite(pass_dir)
        if confirm == back:
            self.reset()
            return self._out(direction=back, reason="confirmed")
        waited = t - self._state_t
        if self.auto_return and waited >= AUTO_RETURN_DELAY_S - _EPS:
            self.reset()
            return self._out(direction=back, reason="auto return")
        if waited >= RETURN_TIMEOUT_S - _EPS:
            return self._abort("return expired")
        return self._out(self._prompt(pass_dir))

    # ----- helpers -----

    def _tolerate(self, ok: bool, dt: float) -> bool:
        """Track a lead dropout; False once it lasted LEAD_DROPOUT_S."""
        if ok:
            self._gap_s = 0.0
            return True
        self._gap_s += dt
        return self._gap_s < LEAD_DROPOUT_S - _EPS

    def _note_lead(self, lead_x, lead_v) -> None:
        if lead_x is not None and lead_v is not None and lead_v == lead_v:
            self._lead_x = lead_x
            self._lead_v = lead_v

    def _prompt(self, pass_dir: str = "left") -> str:
        return prompt_text(self._state, self._prompt_v, self.units, pass_dir)
