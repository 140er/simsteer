import importlib.util
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import pytest

import simsteer.runtime.tripreport as report
from simsteer.runtime.tripreport import (
    HISTORY_FIELDS, HISTORY_MAX, LABELS, append_history, history_entry, load_history,
    render_html, save_history, write_report,
)
from simsteer.runtime.tripstats import TripStats, from_jsonl

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "trip_run.jsonl"
GOLDEN = ROOT / "tests" / "fixtures" / "trip_report_golden.html"
WHEN = datetime(2026, 12, 14, 12, 30, 5, tzinfo=timezone.utc)


def long_trip(interventions=3):
    stats = TripStats()
    for i in range(600):
        stats.tick(i, 1., 25., True, any(s <= i < s + 5 for s in (100, 300, 450)[:interventions]),
                   1.8 if 200 <= i < 205 else .1, .9)
    stats.finish()
    return stats


def history(n):
    return [{"ended": 1_700_000_000 + 86400 * i, "total_km": 10. + i, "engaged_pct_distance": 90.,
             "interventions": i, "per_100km": 2.5 * i, "longest_clean_km": 4., "excursions": 1,
             "top_speed_kph": 88., "score": 70 + i} for i in range(n)]


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nodes = []

    def handle_data(self, data):
        if data.strip():
            self.nodes.append(data.strip())


def text_nodes(page):
    parser = Text()
    parser.feed(page)
    return [n for n in parser.nodes if not n.startswith(("body{", "main{"))]


def test_render_matches_golden_file():
    page = render_html(long_trip(), history(3), WHEN)
    assert page == GOLDEN.read_text(encoding="utf-8")
    assert page == render_html(long_trip(), history(3), WHEN)  # stable


def test_report_shows_the_computed_numbers():
    page = render_html(long_trip(), history(2), WHEN)
    for expected in ("52", "3", "4.88", "195", "90", "97.5", "14.62", "15.00", "20.5", "10.0", "2026-12-14 12:30"):
        assert f">{expected}<" in page, expected
    assert "<tr class=\"now\">" in page
    assert page.count("<tr>") + page.count("<tr class") == 1 + 1 + 2  # header, this trip, 2 earlier


def test_no_timestamp_unless_supplied():
    page = render_html(long_trip(), [])
    assert "UTC" not in page and "2026" not in page
    assert "no previous sessions" in page


def test_report_is_self_contained():
    page = render_html(long_trip(), history(4), WHEN)
    for banned in ("<script", "http", "src=", "href", "url(", "@import", "@font", "<link", "<img", "<iframe"):
        assert banned not in page, banned
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")


def test_privacy_only_numbers_and_fixed_labels_in_html_and_history(tmp_path):
    page = render_html(long_trip(), history(3), WHEN)
    assert "@" not in page and "\\" not in page
    assert not re.search(r"[A-Za-z]:[\\/]", page)
    assert "/" not in re.sub(r"</?[a-z0-9]+[^>]*>|<!DOCTYPE html>", "", page.split("</style>")[1])
    number = re.compile(r"^-?\d+(\.\d+)?$")
    date = re.compile(r"^\d{4}-\d\d-\d\d( \d\d:\d\d)?$")
    stray = [n for n in text_nodes(page) if n not in LABELS and not number.match(n) and not date.match(n)]
    assert stray == []
    # The history file: numbers under fixed keys, no string values at all.
    path = tmp_path / "trip_history.json"
    append_history(path, long_trip(), WHEN)
    raw = path.read_text(encoding="utf-8")
    assert "@" not in raw and "\\" not in raw and "/" not in raw
    assert not re.search(r"[A-Za-z]:", raw)
    data = json.loads(raw)
    assert set(data) == {"sessions"}

    def strings(value):
        if isinstance(value, dict):
            for k, v in value.items():
                yield k
                yield from strings(v)
        elif isinstance(value, list):
            for v in value:
                yield from strings(v)
        elif isinstance(value, str):
            yield value
    assert set(strings(data)) <= {"sessions", *HISTORY_FIELDS}
    assert all(isinstance(v, (int, float)) or v is None for e in data["sessions"] for v in e.values())


def test_history_keeps_last_twenty_and_survives_damage(tmp_path):
    path = tmp_path / "state" / "trip_history.json"
    assert load_history(path) == []
    for i in range(25):
        entries = append_history(path, long_trip(), datetime.fromtimestamp(1_700_000_000 + i, timezone.utc))
    assert len(entries) == HISTORY_MAX
    loaded = load_history(path)
    assert loaded == entries and loaded[0]["ended"] == 1_700_000_005
    assert set(loaded[-1]) == set(HISTORY_FIELDS)
    path.write_text("{broken")
    assert load_history(path) == []
    path.write_text(json.dumps({"sessions": [{"ended": "x", "name": "C:\\x"}, 5,
                                             {"ended": 1., "score": "a", "extra": "b"}]}))
    assert load_history(path) == [{**dict.fromkeys(HISTORY_FIELDS), "ended": 1.}]
    assert save_history(path, history(2)) and load_history(path) == history(2)
    assert not list(path.parent.glob(".*.tmp"))  # atomic save leaves no temp file


def test_history_entry_is_numbers_of_the_session():
    entry = history_entry(long_trip(), WHEN)
    assert entry["ended"] == int(WHEN.timestamp()) and entry["score"] == 52
    assert set(entry) == set(HISTORY_FIELDS)


def test_write_report_names_file_by_utc_time_and_never_overwrites(tmp_path):
    out = tmp_path / "reports"
    first = write_report(long_trip(), out, history(1), WHEN)
    second = write_report(long_trip(), out, history(1), WHEN)
    assert first.name == "trip-20261214T123005Z.html"
    assert second.name == "trip-20261214T123005Z-2.html"
    assert first.read_text(encoding="utf-8") == render_html(long_trip(), history(1), WHEN)
    assert sorted(p.name for p in out.iterdir()) == sorted([first.name, second.name])


def test_degenerate_sessions_render(tmp_path):
    for stats in (TripStats(), from_jsonl(FIXTURE)):
        page = render_html(stats, [])
        assert "nan" not in page.lower() and "None" not in page
        assert "not enough engaged driving" in page and ">n a<" in page
    assert "<b class=\"none\">n a</b>" in render_html(TripStats(), [])


def test_cli_writes_report_and_records_history(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("trip_report", ROOT / "tools" / "trip_report.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    out, hist = tmp_path / "trip.html", tmp_path / "trip_history.json"
    assert cli.main([str(FIXTURE), "-o", str(out), "--history", str(hist), "--record"]) == 0
    assert out.read_text(encoding="utf-8") == render_html(from_jsonl(FIXTURE), [])
    assert len(load_history(hist)) == 1
    assert cli.main([str(FIXTURE), "--history", str(hist)]) == 0  # stdout
    assert "<tr class=\"now\">" in capsys.readouterr().out
    with pytest.raises(SystemExit) as bad:
        cli.main([str(tmp_path / "missing.jsonl")])
    assert bad.value.code == 2
    with pytest.raises(SystemExit) as usage:
        cli.main([str(FIXTURE), "--record"])
    assert usage.value.code == 2


def test_cli_reports_unwritable_outputs(tmp_path):
    spec = importlib.util.spec_from_file_location("trip_report", ROOT / "tools" / "trip_report.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    blocker = tmp_path / "file"
    blocker.write_text("x")  # a file where a directory is needed
    with pytest.raises(SystemExit) as out:
        cli.main([str(FIXTURE), "-o", str(blocker / "trip.html")])
    assert out.value.code == 2
    with pytest.raises(SystemExit) as hist:
        cli.main([str(FIXTURE), "--history", str(blocker / "h.json"), "--record"])
    assert hist.value.code == 2
