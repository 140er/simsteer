"""Numeric trip statistics for a driving session.

`TripStats` is a plain-value accumulator: the caller feeds it one `tick` per
control frame and the numeric event codes of docs/diagnostics.md through
`event`. It reads no frames, game or truck names, paths, or device
identifiers, and stores only counters, so nothing it holds can identify a
person or a machine. `from_jsonl` rebuilds the same numbers from a
`--log-jsonl` run log or an incident JSON dump after the fact.

Engaged driving means the output is active and the player is not overriding
it. A stretch without intervention is a run of engaged driving that ends at the
next intervention (code 1) or when engagement stops.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from simsteer.runtime.diagnostics import (
    AUTO_DISENGAGE, EXECUTOR_FAULT, FAULT, INVALID_DATA, LANE_EXCURSION, USER_TAKEOVER,
)

# Frame gaps longer than this are not extrapolated at the last speed: a stall
# or pause would otherwise add phantom distance.
MAX_DT_S = 2.
# Lane offset beyond this from the lane centre is an excursion (as in the
# diagnostics recorder), counted once on entry and only on a confident lane.
EXCURSION_OFFSET_M = 1.5
EXCURSION_MIN_CONF = .5
# The same event code reported twice inside this window is one event, so a
# caller may feed both `tick` flags and `event` without double counting.
DEDUPE_S = 1.
DEDUPED_CODES = (USER_TAKEOVER, LANE_EXCURSION)
# Codes that count as faults in the drive score: invalid input, frame-rate
# stop, executor fault, and any other stop_output reason.
FAULT_CODES = (INVALID_DATA, AUTO_DISENGAGE, EXECUTOR_FAULT, FAULT)
# Rates need some engaged distance behind them; below this they are unknown.
MIN_RATE_KM = .5

# Drive score, 0 to 100 (higher is better), deterministic:
#   100 - intervention penalty - excursion penalty - fault penalty
# Interventions and excursions are rates per 100 engaged km.
SCORE_PER_INTERVENTION_RATE = 2.   # points per intervention per 100 engaged km
SCORE_INTERVENTION_CAP = 60.       # an unfit trip loses at most this much here
SCORE_PER_EXCURSION_RATE = 1.      # points per excursion per 100 engaged km
SCORE_EXCURSION_CAP = 20.          # excursions weigh less than a takeover
SCORE_PER_FAULT = 5.               # points per fault, flat
SCORE_FAULT_CAP = 20.              # a fault storm should not zero a clean drive

MPS_TO_KPH = 3.6


def _finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


class TripStats:
    def __init__(self):
        self.total_m = 0.
        self.engaged_m = 0.
        self.total_s = 0.
        self.engaged_s = 0.
        self.top_speed_mps = 0.
        self.event_counts: dict[int, int] = {}
        self.longest_clean_m = 0.
        self.longest_clean_s = 0.
        self._clean_m = 0.
        self._clean_s = 0.
        self._manual = False
        self._excursion = False
        self._last_event_t: dict[int, float] = {}
        self._last_t = None

    def _end_stretch(self):
        self.longest_clean_m = max(self.longest_clean_m, self._clean_m)
        self.longest_clean_s = max(self.longest_clean_s, self._clean_s)
        self._clean_m = self._clean_s = 0.

    def event(self, code, t):
        """Count a numeric event code; codes 1 and 7 repeat-guard within DEDUPE_S."""
        if not isinstance(code, int) or isinstance(code, bool) or not 1 <= code <= 12:
            return
        t = float(t) if _finite(t) else None
        if code in DEDUPED_CODES and t is not None:
            last = self._last_event_t.get(code)
            if last is not None and abs(t - last) < DEDUPE_S:
                return
            self._last_event_t[code] = t
        self.event_counts[code] = self.event_counts.get(code, 0) + 1
        if code == USER_TAKEOVER:
            self._end_stretch()

    def tick(self, t, dt, speed_mps, engaged, manual_override,
             lane_offset_m=None, lane_conf=None):
        """Advance by one frame. Bad numbers skip the frame's distance, not the events."""
        manual = bool(manual_override)
        if manual and not self._manual:
            self.event(USER_TAKEOVER, t)
        self._manual = manual
        excursion = (_finite(lane_offset_m) and _finite(lane_conf)
                     and lane_conf >= EXCURSION_MIN_CONF
                     and abs(lane_offset_m) > EXCURSION_OFFSET_M)
        if excursion and not self._excursion:
            self.event(LANE_EXCURSION, t)
        self._excursion = excursion
        if not (_finite(dt) and _finite(speed_mps)) or dt <= 0.:
            return
        dt = min(float(dt), MAX_DT_S)
        speed = max(0., float(speed_mps))
        step = speed * dt
        self.total_m += step
        self.total_s += dt
        self.top_speed_mps = max(self.top_speed_mps, speed)
        if engaged and not manual:
            self.engaged_m += step
            self.engaged_s += dt
            self._clean_m += step
            self._clean_s += dt
        else:
            self._end_stretch()

    def finish(self):
        """Close the open stretch; call before reading, safe to repeat."""
        self._end_stretch()

    @property
    def total_km(self):
        return self.total_m / 1000.

    @property
    def engaged_km(self):
        return self.engaged_m / 1000.

    @property
    def engaged_pct_distance(self):
        return 100. * self.engaged_m / self.total_m if self.total_m > 0. else 0.

    @property
    def engaged_pct_time(self):
        return 100. * self.engaged_s / self.total_s if self.total_s > 0. else 0.

    @property
    def interventions(self):
        return self.event_counts.get(USER_TAKEOVER, 0)

    @property
    def excursions(self):
        return self.event_counts.get(LANE_EXCURSION, 0)

    @property
    def faults(self):
        return sum(self.event_counts.get(c, 0) for c in FAULT_CODES)

    @property
    def top_speed_kph(self):
        return self.top_speed_mps * MPS_TO_KPH

    @property
    def longest_clean_km(self):
        return max(self.longest_clean_m, self._clean_m) / 1000.

    @property
    def longest_clean_seconds(self):
        return max(self.longest_clean_s, self._clean_s)

    def _per_100km(self, count):
        km = self.engaged_km
        return 100. * count / km if km >= MIN_RATE_KM else None

    @property
    def per_100km(self):
        """Interventions per 100 engaged km; None below MIN_RATE_KM engaged."""
        return self._per_100km(self.interventions)

    @property
    def excursions_per_100km(self):
        return self._per_100km(self.excursions)

    @property
    def score(self):
        """Drive score 0-100, or None when there is too little engaged driving."""
        rate, exc = self.per_100km, self.excursions_per_100km
        if rate is None:
            return None
        penalty = (min(SCORE_INTERVENTION_CAP, SCORE_PER_INTERVENTION_RATE * rate)
                   + min(SCORE_EXCURSION_CAP, SCORE_PER_EXCURSION_RATE * exc)
                   + min(SCORE_FAULT_CAP, SCORE_PER_FAULT * self.faults))
        return int(round(max(0., min(100., 100. - penalty))))

    def summary(self):
        """Plain numbers only, in a stable key order, for reports and history."""
        def r(value, digits):
            return None if value is None else round(value, digits)
        return {
            "duration_s": round(self.total_s, 1),
            "total_km": round(self.total_km, 3),
            "engaged_km": round(self.engaged_km, 3),
            "engaged_pct_time": round(self.engaged_pct_time, 1),
            "engaged_pct_distance": round(self.engaged_pct_distance, 1),
            "interventions": self.interventions,
            "per_100km": r(self.per_100km, 2),
            "longest_clean_km": round(self.longest_clean_km, 3),
            "longest_clean_s": round(self.longest_clean_seconds, 1),
            "excursions": self.excursions,
            "faults": self.faults,
            "top_speed_kph": round(self.top_speed_kph, 1),
            "score": self.score,
        }


def _read_rows(path):
    path = Path(path)
    if path.is_dir():
        path = next((path / name for name in ("run.jsonl", "replay.jsonl")
                     if (path / name).is_file()), None)
        if path is None:
            raise ValueError("a run.jsonl or replay.jsonl is required")
    with path.open(encoding="utf-8") as f:
        if path.suffix == ".json":
            dump = json.load(f)
            return dump["samples"], dump.get("events") or []
        return [json.loads(line) for line in f if line.strip()], []


def _first_number(row, *names):
    for name in names:
        if _finite(row.get(name)):
            return float(row[name])
    return None


def from_jsonl(path):
    """Rebuild stats from a --log-jsonl run log, a replay folder, or an incident dump.

    Unreadable input raises OSError, ValueError, KeyError or TypeError.
    Missing or null fields are tolerated: a row without a time or speed adds
    nothing. An engaged to disengaged transition is an intervention, or a
    fault (code 6) in a run log when the row carries an output fault. Incident
    dumps list their fault events explicitly, so they are not derived twice.
    """
    rows, events = _read_rows(path)
    stats = TripStats()
    from_incident = Path(path).suffix == ".json"
    prev_t = prev_engaged = prev_fault = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        t = _first_number(row, "t")
        if t is None:
            continue
        dt = 0. if prev_t is None or t < prev_t else t - prev_t
        engaged = row.get("engaged") is True
        fault = bool(row.get("output_fault", row.get("fault")))
        speed = _first_number(row, "actual_speed_mps", "speed_mps", "v_ego")
        probs = row.get("lane_line_probs")
        conf = (min(p for p in probs[1:3] if _finite(p))
                if isinstance(probs, list) and len(probs) >= 3
                and all(_finite(p) for p in probs[1:3]) else None)
        offset = _first_number(row, "lane_offset_m") if row.get("model_fresh") is not False else None
        if prev_engaged and not engaged:
            if not (fault or prev_fault):
                stats.event(USER_TAKEOVER, t)
            elif not from_incident:
                stats.event(FAULT, t)
        stats.tick(t, dt, speed, engaged, False, offset, conf)
        prev_t, prev_engaged, prev_fault = t, engaged, fault
    for entry in events:
        for code in (entry.get("codes") or []) if isinstance(entry, dict) else []:
            stats.event(code, entry.get("t"))
    stats.finish()
    return stats
