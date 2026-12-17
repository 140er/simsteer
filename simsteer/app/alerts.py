"""Driver alerts: openpilot-style levels with hysteresis and cooldowns.

`AlertManager` is pure and UI-free. Each tick the caller passes the current
time and an `AlertInputs` of plain values; the manager returns the one alert
to show (highest level first) and, on a rising edge, the alert whose sound
should play. It reads signals and never feeds anything back, so an alert
can't change the control output.

Levels:
  INFO       a quiet note (manual override, speed limit, low fuel)
  WARNING    be ready: a pre-warning before an automatic disengage (weak
             lane lines, uncertain plan, low fps, telemetry dropping out,
             closing on a lead) and critical fuel
  IMMEDIATE  TAKE OVER: AEB braking, telemetry lost, or a runtime fault,
             while engaged

Nothing flickers: every condition has separate enter and exit thresholds, a
short debounce before it fires, and a minimum time on screen. A sound plays
only on a rising edge, at most once per cooldown per alert, and never for an
alert of a lower level than the one on top.

Co-driver callouts (speed limit changed, low fuel, rest stop soon, damage)
are off unless `codriver=True`, and only fire for values that are not None.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Level(IntEnum):
    INFO = 1
    WARNING = 2
    IMMEDIATE = 3


SOUND_BY_LEVEL = {
    Level.INFO: "alert_info",
    Level.WARNING: "alert_warning",
    Level.IMMEDIATE: "alert_immediate",
}

# ---- thresholds (enter / exit pairs give the hysteresis) ----

# Ego lane-line confidence: mean sigmoid probability of the two inner lines.
# The model disengages well below these, so the pre-warning comes first.
LANE_WEAK_ENTER = 0.55
LANE_WEAK_EXIT = 0.65

# Plan uncertainty, as the caller's summary of plan_std (metres of lateral
# standard deviation at the lookahead). Higher means less sure.
PLAN_STD_ENTER = 1.0
PLAN_STD_EXIT = 0.7

# Frame rate (Hz). The low-fps flag from the loop counts too.
FPS_LOW_ENTER = 10.0
FPS_LOW_EXIT = 12.0

# Lead time-to-collision (s), for a lead the model is confident exists.
LEAD_PROB_MIN = 0.5
LEAD_TTC_ENTER = 2.5
LEAD_TTC_EXIT = 3.5

# Telemetry dropout: warn early, escalate to TAKE OVER if it persists.
TELEMETRY_WARN_S = 0.3
TELEMETRY_LOST_S = 1.0

# The lane/plan/fps pre-warnings are pointless at a standstill.
MIN_PREWARN_SPEED_MPS = 3.0

# Debounce: a condition must hold this long before it fires (s).
DEBOUNCE_S = {
    "lane_weak": 0.3,
    "plan_uncertain": 0.3,
    "low_fps": 1.0,
    "lead_close": 0.1,
    "manual_override": 0.2,
    "uncalibrated": 1.0,
    "speed_limit": 1.0,
}
DEFAULT_DEBOUNCE_S = 0.0

# Minimum time an alert stays up once it has fired (s), by level.
MIN_SHOW_S = {Level.INFO: 3.0, Level.WARNING: 2.0, Level.IMMEDIATE: 2.0}

# Per-alert sound cooldown (s), by level; co-driver alerts override below.
COOLDOWN_S = {Level.INFO: 10.0, Level.WARNING: 6.0, Level.IMMEDIATE: 3.0}
COOLDOWN_OVERRIDE_S = {"fuel_low": 300.0, "fuel_critical": 120.0,
                       "rest_soon": 300.0, "damage": 120.0,
                       "speed_limit": 2.0}

# Two sounds closer than this are suppressed unless the later one is a
# higher level than the earlier one.
GLOBAL_SOUND_GAP_S = 0.8

# Co-driver callouts.
FUEL_LOW_ENTER_M = 80_000.0
FUEL_LOW_EXIT_M = 100_000.0
FUEL_CRITICAL_ENTER_M = 30_000.0
FUEL_CRITICAL_EXIT_M = 40_000.0
REST_SOON_ENTER_S = 1800.0
REST_SOON_EXIT_S = 2100.0
DAMAGE_ENTER = 0.15
DAMAGE_EXIT = 0.10
SPEED_LIMIT_MIN_CHANGE_MPS = 1.0


@dataclass(frozen=True)
class Alert:
    key: str
    level: Level
    text: str

    @property
    def sound(self) -> str:
        return SOUND_BY_LEVEL[self.level]


@dataclass
class AlertInputs:
    """One tick of plain values. None means "not available"."""
    engaged: bool = False
    calibrated: bool = True
    lane_line_probs: tuple[float, ...] | None = None   # (4,), outer..outer
    plan_std: float | None = None
    lead_prob: float = 0.0
    lead_ttc: float | None = None
    aeb: bool = False
    fps: float | None = None
    low_fps: bool = False
    telemetry_ok: bool = True
    fault: bool = False
    manual_override: bool = False
    speed: float = 0.0                                   # m/s
    speed_limit_mps: float | None = None
    fuel_range_m: float | None = None
    rest_stop_s: float | None = None
    damage: float | None = None                          # 0..1


@dataclass(frozen=True)
class AlertOutput:
    alert: Alert | None            # highest priority alert to show
    sound: Alert | None            # alert to play a sound for this tick
    active: tuple[Alert, ...]      # everything showing, best first


# Order of this table is the tie-break inside a level (earlier wins).
_ORDER = ("aeb", "fault", "telemetry_lost", "telemetry_warn", "lead_close",
          "lane_weak", "plan_uncertain", "low_fps", "fuel_critical",
          "manual_override", "uncalibrated", "speed_limit", "fuel_low",
          "rest_soon", "damage")


class _Track:
    """State of one alert: debounced hysteresis plus on-screen hold."""

    def __init__(self) -> None:
        self.active = False
        self.pending_since: float | None = None
        self.shown_until = 0.0
        self.last_sound = -1e9
        self.alert: Alert | None = None

    def step(self, now: float, enter: bool, hold: bool,
             debounce: float, min_show: float) -> bool:
        """Advance one tick. Returns True on the rising edge."""
        raw = hold if self.active else enter
        if not raw:
            self.active = False
            self.pending_since = None
            return False
        if self.active:
            return False
        if self.pending_since is None:
            self.pending_since = now
        if now - self.pending_since < debounce:
            return False
        self.active = True
        self.shown_until = max(self.shown_until, now + min_show)
        return True

    def present(self, now: float) -> bool:
        return self.active or now < self.shown_until


class AlertManager:
    def __init__(self, codriver: bool = False) -> None:
        self.codriver = codriver
        self._tracks = {k: _Track() for k in _ORDER}
        self._telemetry_down_since: float | None = None
        self._limit_base: float | None = None
        self._limit_now: float | None = None
        self._last_sound_t = -1e9
        self._last_sound_level = 0

    def reset(self) -> None:
        self.__init__(self.codriver)

    def update(self, now: float, inp: AlertInputs) -> AlertOutput:
        conds = self._conditions(now, inp)
        edges: list[Alert] = []
        for key in _ORDER:
            tr = self._tracks[key]
            level, text, enter, hold = conds.get(
                key, (Level.INFO, "", False, False))
            rose = tr.step(now, enter, hold,
                           DEBOUNCE_S.get(key, DEFAULT_DEBOUNCE_S),
                           MIN_SHOW_S[level])
            if text and (rose or tr.active):
                tr.alert = Alert(key, level, text)
            if rose and key == "speed_limit":
                # Announced: the new limit is the baseline for the next change.
                self._limit_base = self._limit_now
            if rose and tr.alert is not None:
                edges.append(tr.alert)

        shown = sorted(
            (tr.alert for key, tr in self._tracks.items()
             if tr.present(now) and tr.alert is not None),
            key=lambda a: (-a.level, _ORDER.index(a.key)))
        top = shown[0] if shown else None

        sound = None
        for a in sorted(edges, key=lambda a: (-a.level, _ORDER.index(a.key))):
            if top is not None and a.level < top.level:
                continue
            if not self._sound_allowed(now, a):
                continue
            sound = a
            break
        if sound is not None:
            self._tracks[sound.key].last_sound = now
            self._last_sound_t = now
            self._last_sound_level = int(sound.level)
        return AlertOutput(top, sound, tuple(shown))

    def _sound_allowed(self, now: float, a: Alert) -> bool:
        cooldown = COOLDOWN_OVERRIDE_S.get(a.key, COOLDOWN_S[a.level])
        if now - self._tracks[a.key].last_sound < cooldown:
            return False
        if (now - self._last_sound_t < GLOBAL_SOUND_GAP_S
                and int(a.level) <= self._last_sound_level):
            return False
        return True

    # ---- conditions: key -> (level, text, enter, hold) ----

    def _conditions(self, now: float, inp: AlertInputs) -> dict:
        c: dict = {}
        eng = inp.engaged
        moving = inp.speed >= MIN_PREWARN_SPEED_MPS

        # Telemetry dropout: warning, then TAKE OVER if it persists.
        if inp.telemetry_ok:
            self._telemetry_down_since = None
            down = 0.0
        else:
            if self._telemetry_down_since is None:
                self._telemetry_down_since = now
            down = now - self._telemetry_down_since
        warn = eng and down >= TELEMETRY_WARN_S
        lost = eng and down >= TELEMETRY_LOST_S
        c["telemetry_warn"] = (Level.WARNING, "Telemetry lost: be ready",
                               warn, warn)
        c["telemetry_lost"] = (Level.IMMEDIATE, "TAKE OVER: telemetry lost",
                               lost, lost)
        c["aeb"] = (Level.IMMEDIATE, "TAKE OVER: braking",
                    eng and inp.aeb, eng and inp.aeb)
        c["fault"] = (Level.IMMEDIATE, "TAKE OVER: system fault",
                      eng and inp.fault, eng and inp.fault)

        # Pre-warnings for a disengage the model is about to make.
        probs = inp.lane_line_probs
        if probs is not None and len(probs) >= 3:
            conf = (probs[1] + probs[2]) / 2.0
            enter = eng and moving and conf < LANE_WEAK_ENTER
            hold = eng and moving and conf < LANE_WEAK_EXIT
        else:
            enter = hold = False
        c["lane_weak"] = (Level.WARNING, "Lane lines weak: be ready",
                          enter, hold)

        if inp.plan_std is not None:
            enter = eng and moving and inp.plan_std > PLAN_STD_ENTER
            hold = eng and moving and inp.plan_std > PLAN_STD_EXIT
        else:
            enter = hold = False
        c["plan_uncertain"] = (Level.WARNING, "Path uncertain: be ready",
                               enter, hold)

        if inp.fps is not None:
            low_e = inp.fps < FPS_LOW_ENTER
            low_h = inp.fps < FPS_LOW_EXIT
        else:
            low_e = low_h = False
        c["low_fps"] = (Level.WARNING, "Low frame rate: be ready",
                        eng and moving and (low_e or inp.low_fps),
                        eng and moving and (low_h or inp.low_fps))

        lead = inp.lead_prob > LEAD_PROB_MIN and inp.lead_ttc is not None
        ttc = inp.lead_ttc if lead else None
        c["lead_close"] = (Level.WARNING, "Closing on lead: be ready",
                           eng and ttc is not None and ttc < LEAD_TTC_ENTER,
                           eng and ttc is not None and ttc < LEAD_TTC_EXIT)

        c["manual_override"] = (Level.INFO, "Manual override",
                                eng and inp.manual_override,
                                eng and inp.manual_override)
        c["uncalibrated"] = (Level.INFO, "Not calibrated: steering may be rough",
                             eng and not inp.calibrated,
                             eng and not inp.calibrated)

        if self.codriver:
            self._codriver(now, inp, c)
        return c

    def _codriver(self, now: float, inp: AlertInputs, c: dict) -> None:
        f = inp.fuel_range_m
        if f is not None:
            km = int(round(f / 1000.0))
            c["fuel_critical"] = (Level.WARNING, f"Fuel critical: {km} km left",
                                  f < FUEL_CRITICAL_ENTER_M,
                                  f < FUEL_CRITICAL_EXIT_M)
            c["fuel_low"] = (Level.INFO, f"Low fuel: {km} km left",
                             f < FUEL_LOW_ENTER_M, f < FUEL_LOW_EXIT_M)
        r = inp.rest_stop_s
        if r is not None:
            mins = max(0, int(round(r / 60.0)))
            c["rest_soon"] = (Level.INFO, f"Rest stop soon: {mins} min",
                              r < REST_SOON_ENTER_S, r < REST_SOON_EXIT_S)
        d = inp.damage
        if d is not None:
            c["damage"] = (Level.INFO, f"Truck damage {int(round(d * 100))}%",
                           d >= DAMAGE_ENTER, d >= DAMAGE_EXIT)
        lim = inp.speed_limit_mps
        if lim is not None and lim > 0:
            if self._limit_base is None:
                self._limit_base = lim
            self._limit_now = lim
            changed = abs(lim - self._limit_base) >= SPEED_LIMIT_MIN_CHANGE_MPS
            kmh = int(round(lim * 3.6 / 5.0)) * 5
            c["speed_limit"] = (Level.INFO, f"Speed limit {kmh}",
                                changed, changed)
