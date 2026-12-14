import importlib.util
import json
import math
from pathlib import Path

import pytest

import simsteer.runtime.tripstats as ts
from simsteer.runtime.tripstats import TripStats, from_jsonl

FIXTURE = Path(__file__).parent / "fixtures" / "trip_run.jsonl"


def scripted_trip():
    """Ten minutes at 1 Hz: 25 m/s, one 30 m/s tick, 3 five-second overrides, 1 excursion."""
    stats = TripStats()
    manual_starts = (100, 300, 450)
    for i in range(600):
        manual = any(s <= i < s + 5 for s in manual_starts)
        offset, conf = (1.8, .9) if 200 <= i < 205 else (.1, .9)
        if i == 250:
            offset, conf = 2., .3  # not confident: no excursion
        stats.tick(i, 1., 30. if i == 50 else 25., True, manual, offset, conf)
    stats.finish()
    return stats


def test_scripted_ten_minute_trip_matches_hand_computed_values():
    s = scripted_trip()
    # 599 ticks at 25 m/s plus one at 30 m/s; 15 override seconds are not engaged.
    assert s.total_m == 599 * 25 + 30 == 15005
    assert s.engaged_m == 584 * 25 + 30 == 14630
    assert s.total_s == 600 and s.engaged_s == 585
    assert s.engaged_pct_time == 97.5
    assert s.engaged_pct_distance == pytest.approx(100 * 14630 / 15005)
    assert s.interventions == 3 and s.excursions == 1 and s.faults == 0
    # Clean stretches in engaged ticks: 100, 195, 145, 145; the longest is 195 s.
    assert s.longest_clean_seconds == 195
    assert s.longest_clean_km == 4.875
    assert s.top_speed_kph == pytest.approx(108.)
    assert s.per_100km == pytest.approx(300 / 14.63)
    # 100 - 2 * 20.5058 (interventions) - 1 * 6.8353 (excursion) = 52.15
    assert s.score == 52
    assert s.summary()["score"] == 52 and s.summary()["interventions"] == 3


def test_zero_distance_and_all_manual_sessions_do_not_divide_by_zero():
    empty = TripStats()
    assert empty.engaged_pct_distance == 0 and empty.engaged_pct_time == 0
    assert empty.per_100km is None and empty.score is None
    assert empty.longest_clean_km == 0 and empty.top_speed_kph == 0
    assert empty.summary()["total_km"] == 0
    parked = TripStats()
    for i in range(10):
        parked.tick(i, 1., 0., True, False)
    assert parked.total_m == 0 and parked.engaged_pct_distance == 0 and parked.score is None
    manual = TripStats()
    for i in range(600):
        manual.tick(i, 1., 25., False, True, .1, .9)
    assert manual.total_km == 15 and manual.engaged_km == 0
    assert manual.engaged_pct_distance == 0 and manual.engaged_pct_time == 0
    assert manual.per_100km is None and manual.score is None
    assert manual.interventions == 1  # one override onset, not one per frame
    json.dumps(manual.summary(), allow_nan=False)


def test_bad_numbers_never_poison_the_totals():
    s = TripStats()
    for dt, v in ((1., float("nan")), (float("inf"), 20.), (-1., 20.), (0., 20.),
                  (None, 20.), (1., None), ("x", 20.), (True, True)):
        s.tick(0., dt, v, True, False, float("nan"), None)
    assert s.total_m == 0. and s.total_s == 0.  # nothing usable, bools included
    s.tick(1., 100., 20., True, False)  # a long stall is not extrapolated
    assert s.total_s == ts.MAX_DT_S
    s.event("x", 1.), s.event(0, 1.), s.event(13, 1.), s.event(True, 1.), s.event(1.5, 1.)
    assert s.event_counts == {}
    assert math.isfinite(s.total_m)


def test_events_dedupe_ticks_and_dedupe_window():
    s = TripStats()
    s.tick(10., 1., 20., True, True, 2., .9)
    s.event(1, 10.2), s.event(7, 10.2)  # same onsets reported again
    assert s.interventions == 1 and s.excursions == 1
    s.event(1, 12.), s.event(7, 12.)
    assert s.interventions == 2 and s.excursions == 2
    for code in range(2, 7):
        s.event(code, 20.), s.event(code, 20.)
    assert s.event_counts[4] == 2  # only codes 1 and 7 repeat-guard
    assert s.faults == 2 * 4  # codes 3, 4, 5, 6


def test_fault_codes_and_other_codes_count_separately():
    s = TripStats()
    for i in range(300):
        s.tick(i, 1., 25., True, False)
    s.event(8, 5.), s.event(2, 6.)
    assert s.faults == 0 and s.event_counts == {8: 1, 2: 1} and s.score == 100
    s.event(4, 7.), s.event(5, 8.), s.event(3, 9.)
    assert s.faults == 3 and s.score == 85  # 3 faults at 5 points


def test_score_is_clamped_deterministic_and_none_on_short_drives():
    s = TripStats()
    for i in range(300):  # 7.5 km engaged
        s.tick(i, 1., 25., True, False)
    for i in range(40):
        s.event(1, 1000. + 5 * i), s.event(7, 1000. + 5 * i)
    for code in (4, 5, 6) * 10:
        s.event(code, 1.)
    assert s.score == 0  # 60 + 20 + 20 points lost, never below zero
    assert s.score == s.score
    short = TripStats()
    short.tick(0, 1., 100., True, False)  # 0.1 km engaged, below MIN_RATE_KM
    assert short.score is None and short.per_100km is None
    clean = TripStats()
    for i in range(300):
        clean.tick(i, 1., 25., True, False)
    assert clean.score == 100


def test_longest_clean_stretch_includes_the_open_stretch():
    s = TripStats()
    for i in range(10):
        s.tick(i, 1., 10., True, False)
    assert s.longest_clean_km == .1 and s.longest_clean_seconds == 10
    s.tick(10, 1., 10., False, False)  # disengaging closes it
    assert s.longest_clean_km == .1
    s.finish(), s.finish()
    assert s.longest_clean_seconds == 10


def test_from_jsonl_fixture_matches_hand_count(tmp_path):
    # 12 samples at 20 m/s, 1 s apart (plus one empty row and a null speed
    # that falls back to v_ego): 11 intervals = 220 m. Engaged at 2..6 and
    # 8..10 = 8 s = 160 m. Takeover at 7, excursion at 10, fault stop at 11.
    s = from_jsonl(FIXTURE)
    assert s.total_m == 220 and s.engaged_m == 160
    assert s.total_s == 11 and s.engaged_s == 8
    assert s.interventions == 1 and s.excursions == 1 and s.event_counts == {1: 1, 6: 1, 7: 1}
    assert s.longest_clean_km == .1 and s.longest_clean_seconds == 5
    assert s.top_speed_kph == pytest.approx(72.)
    assert s.score is None  # 0.16 km engaged is too little for a rate
    folder = tmp_path / "replay"
    folder.mkdir()
    (folder / "run.jsonl").write_bytes(FIXTURE.read_bytes())
    assert from_jsonl(folder).summary() == s.summary()


def test_from_jsonl_tolerates_missing_and_null_fields(tmp_path):
    log = tmp_path / "run.jsonl"
    log.write_text("\n".join([
        "", json.dumps({"t": 0.}), json.dumps({"t": None, "v_ego": 3}), json.dumps([1, 2]),
        json.dumps({"t": 1., "actual_speed_mps": None, "v_ego": None, "engaged": None,
                    "lane_line_probs": None, "lane_offset_m": None, "model_fresh": None}),
        json.dumps({"t": 2., "v_ego": 10., "engaged": True, "lane_line_probs": [1, "x"],
                    "lane_offset_m": 5.}),
        json.dumps({"t": 1.5, "v_ego": 10., "engaged": True}),  # clock stepped back: no negative time
    ]))
    s = from_jsonl(log)
    assert s.total_m == 10. and s.excursions == 0 and s.interventions == 0


def test_from_jsonl_unreadable_input_raises(tmp_path):
    for bad in (tmp_path / "missing.jsonl", tmp_path):
        with pytest.raises((OSError, ValueError)):
            from_jsonl(bad)
    broken = tmp_path / "run.jsonl"
    broken.write_text("{not json")
    with pytest.raises(ValueError):
        from_jsonl(broken)
    (tmp_path / "noss.json").write_text("[]")
    with pytest.raises(TypeError):
        from_jsonl(tmp_path / "noss.json")


def test_from_incident_dump_dedupes_events_against_samples(tmp_path):
    samples = [{"t": float(t), "speed_mps": 10., "engaged": t < 3, "fault": t == 3,
                "model_fresh": True, "lane_line_probs": [.9, .9, .9, .9],
                "lane_offset_m": 2. if t == 4 else 0.} for t in range(6)]
    dump = {"schema": 1, "events": [{"t": 3., "codes": [1, 4]}, {"t": 4., "codes": [7]}],
            "samples": samples}
    path = tmp_path / "20261108T120000123456Z.json"
    path.write_text(json.dumps(dump))
    s = from_jsonl(path)
    # The disengage at 3 carries a fault flag, so the sample row derives no
    # takeover; the dump's own event 1 provides it. Event 4 is a fault.
    assert s.event_counts == {1: 1, 4: 1, 7: 1}
    assert s.total_m == 50 and s.engaged_m == 20
    assert s.faults == 1


def test_from_replay_of_synthetic_clip_matches_independent_sum(tmp_path, monkeypatch):
    from test_replay import FakeModel
    spec = importlib.util.spec_from_file_location(
        "make_synthetic_clip", Path(__file__).resolve().parents[1] / "tools" / "make_synthetic_clip.py")
    clip_tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clip_tool)
    clip = tmp_path / "clip"
    assert clip_tool.main(["--out", str(clip), "--frames", "40"]) == 0
    log = tmp_path / "run.jsonl"
    monkeypatch.setattr("simsteer.runtime.loop.DrivingModel", FakeModel)
    from simsteer.app.main import main
    assert main(["--source", str(clip), "--headless", "--log-jsonl", str(log)]) == 0
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) > 10
    expected = sum((b["t"] - a["t"]) * b["actual_speed_mps"]
                   for a, b in zip(rows, rows[1:]) if b["actual_speed_mps"] is not None)
    s = from_jsonl(log)
    assert s.total_m == pytest.approx(expected)
    assert s.engaged_m == 0 and s.interventions == 0  # a replay has no pad
    assert s.top_speed_mps == pytest.approx(max(r["actual_speed_mps"] or 0. for r in rows[1:]))
