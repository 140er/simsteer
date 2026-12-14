"""One-page HTML trip recap and a small session history.

The report is a single self-contained file: inline CSS, no script, no network
reference, no external font. Privacy: it holds numbers and the fixed labels in
`LABELS` only. No frames, game or truck names, paths, device identifiers, or
user names go into the report or the history file, and the only date is the
one the caller supplies. The history file is a JSON object of numbers: the
last `HISTORY_MAX` sessions, each with the numeric fields in `HISTORY_FIELDS`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path

from simsteer.state import atomic_save_bytes, atomic_save_json, read_json_object

HISTORY_MAX = 20
HISTORY_FILE = "trip_history.json"
# Compared against the current trip in the table: newest sessions first.
TABLE_ROWS = 5
HISTORY_FIELDS = ("ended", "total_km", "engaged_pct_distance", "interventions",
                  "per_100km", "longest_clean_km", "excursions", "top_speed_kph", "score")

# Every word the report can show besides numbers and the supplied date.
L = {
    "title": "SimSteer trip report", "score": "Drive score", "of100": "out of 100",
    "noscore": "not enough engaged driving", "na": "n a", "utc": "UTC",
    "engaged_km": "Engaged distance", "engaged_pct": "Engaged share of trip",
    "by_dist": "by distance", "by_time": "by time", "interventions": "Interventions",
    "per100": "per 100 engaged km", "longest": "Longest stretch without intervention",
    "excursions": "Lane excursions", "top": "Top speed", "faults": "Faults",
    "trip_km": "Trip distance", "trip_time": "Trip time", "history": "Previous sessions",
    "km": "km", "kph": "kph", "min": "min", "s": "s", "pct": "%",
    "no_history": "no previous sessions", "this_trip": "This trip",
    "h_date": "Date", "h_km": "Distance km", "h_engaged": "Engaged %",
    "h_rate": "Interventions per 100 km", "h_clean": "Clean stretch km",
    "h_exc": "Excursions", "h_score": "Score",
}
LABELS = frozenset(L.values())

# Colours match the HUD palette (simsteer/ui/hud.py), converted from BGR.
STYLE = (
    "body{margin:0;padding:32px 16px;background:#232526;color:#f2f2f2;"
    "font-family:sans-serif}"
    "main{max-width:760px;margin:0 auto}"
    "h1{font-size:22px;margin:0 0 4px}"
    ".when{color:#a4a4a4;margin:0 0 24px;font-size:14px}"
    ".score{display:flex;align-items:baseline;gap:12px;margin:0 0 24px}"
    ".score b{font-size:72px;line-height:1}"
    ".score span{color:#a4a4a4}"
    ".good{color:#63e071}.fair{color:#f0dc5f}.poor{color:#ff5555}.none{color:#a4a4a4}"
    ".bar{height:10px;background:#333230;border-radius:5px;overflow:hidden;margin:0 0 24px}"
    ".bar i{display:block;height:100%;background:#40bedd}"
    ".grid{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin:0 0 28px}"
    ".tile{background:#333230;border-radius:8px;padding:12px 16px}"
    ".tile small{display:block;color:#a4a4a4;font-size:13px}"
    ".tile b{font-size:26px}"
    ".tile em{color:#a4a4a4;font-style:normal;font-size:14px}"
    "h2{font-size:16px;color:#a4a4a4;margin:0 0 8px}"
    "table{width:100%;border-collapse:collapse;font-size:14px}"
    "th,td{text-align:right;padding:6px 8px;border-bottom:1px solid #333230}"
    "th{color:#a4a4a4;font-weight:normal}"
    "th:first-child,td:first-child{text-align:left}"
    "tr.now td{color:#40bedd;font-weight:bold}"
)


def _num(value, digits=1):
    return L["na"] if value is None else f"{value:.{digits}f}"


def _tone(score):
    return "none" if score is None else "good" if score >= 80 else "fair" if score >= 60 else "poor"


def _tile(label, value, *notes):
    """Each text node is one fixed label or one number, so the output is auditable."""
    extra = "".join(f" <em>{escape(n)}</em>" for n in notes)
    return (f"<div class=\"tile\"><small>{escape(label)}</small>"
            f"<b>{escape(value)}</b>{extra}</div>")


def _date(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%M")


def history_entry(stats, when):
    """The numbers one session adds to the history; `ended` is epoch seconds."""
    s = stats.summary()
    return {"ended": int(when.timestamp()), **{k: s[k] for k in HISTORY_FIELDS[1:]}}


def _clean_history(entries):
    out = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        row = {}
        for key in HISTORY_FIELDS:
            value = entry.get(key)
            row[key] = (value if isinstance(value, (int, float))
                        and not isinstance(value, bool) else None)
        if row["ended"] is not None:
            out.append(row)
    return out[-HISTORY_MAX:]


def load_history(path):
    """Read the history file; a missing or damaged file is an empty history."""
    try:
        return _clean_history(read_json_object(Path(path)).get("sessions"))
    except (OSError, ValueError):
        return []


def save_history(path, entries):
    return atomic_save_json(Path(path), {"sessions": _clean_history(entries)})


def append_history(path, stats, when):
    entries = load_history(path) + [history_entry(stats, when)]
    save_history(path, entries)
    return _clean_history(entries)


def render_html(stats, history=(), when=None):
    """Render the report. `history` holds earlier sessions only, oldest first."""
    s = stats.summary()
    score = s["score"]
    body = [f"<h1>{escape(L['title'])}</h1>"]
    if when is not None:
        stamp = when.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
        body.append(f"<p class=\"when\"><span>{stamp}</span> <span>{L['utc']}</span></p>")
    body += [
        f"<div class=\"score\"><b class=\"{_tone(score)}\">{_num(score, 0)}</b>"
        f"<span>{escape(L['of100'] if score is not None else L['noscore'])}</span></div>",
        f"<div class=\"bar\"><i style=\"width:{s['engaged_pct_distance']:.1f}%\"></i></div>",
        "<div class=\"grid\">",
        _tile(L["engaged_pct"], _num(s["engaged_pct_distance"]), L["pct"], L["by_dist"],
              _num(s["engaged_pct_time"]), L["pct"], L["by_time"]),
        _tile(L["engaged_km"], _num(s["engaged_km"], 2), L["km"]),
        _tile(L["interventions"], str(s["interventions"]), _num(s["per_100km"]), L["per100"]),
        _tile(L["longest"], _num(s["longest_clean_km"], 2), L["km"],
              _num(s["longest_clean_s"], 0), L["s"]),
        _tile(L["excursions"], str(s["excursions"])),
        _tile(L["top"], _num(s["top_speed_kph"], 0), L["kph"]),
        _tile(L["faults"], str(s["faults"])),
        _tile(L["trip_km"], _num(s["total_km"], 2), L["km"], _num(s["duration_s"] / 60), L["min"]),
        "</div>",
        f"<h2>{escape(L['history'])}</h2>",
        _table(s, _clean_history(list(history))),
    ]
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>{escape(L['title'])}</title><style>{STYLE}</style></head>\n"
            "<body><main>\n" + "\n".join(body) + "\n</main></body></html>\n")


def _table(s, history):
    heads = ("h_date", "h_km", "h_engaged", "h_rate", "h_clean", "h_exc", "h_score")
    rows = ["<table><tr>" + "".join(f"<th>{escape(L[h])}</th>" for h in heads) + "</tr>"]

    def line(date, d, now=False):
        cells = (date, _num(d["total_km"]), _num(d["engaged_pct_distance"], 0),
                 _num(d["per_100km"]), _num(d["longest_clean_km"]),
                 str(int(d["excursions"] or 0)), _num(d["score"], 0))
        mark = " class=\"now\"" if now else ""
        return f"<tr{mark}>" + "".join(f"<td>{escape(c)}</td>" for c in cells) + "</tr>"

    rows.append(line(L["this_trip"], s, now=True))
    for entry in reversed(history[-TABLE_ROWS:]):
        rows.append(line(_date(entry["ended"]), entry))
    if not history:
        rows.append(f"<tr><td colspan=\"7\">{escape(L['no_history'])}</td></tr>")
    return "\n".join(rows) + "\n</table>"


def write_report(stats, directory, history=(), when=None):
    """Write trip-<UTC timestamp>.html atomically; returns its path or None."""
    when = when or datetime.now(timezone.utc)
    stamp = when.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(directory)
    path = directory / f"trip-{stamp}.html"
    n = 1
    while path.exists():
        n += 1
        path = directory / f"trip-{stamp}-{n}.html"
    ok = atomic_save_bytes(path, render_html(stats, history, when).encode("utf-8"))
    return path if ok else None
