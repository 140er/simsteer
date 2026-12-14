"""Write a one-page HTML trip report from a run log or incident recording.

Replay or drive with --log-jsonl run.jsonl first. The report holds numbers
and fixed labels only: no frames, names, paths, or device identifiers.

    python tools/trip_report.py run.jsonl -o trip.html
    python tools/trip_report.py run.jsonl --history trip_history.json --record
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simsteer.runtime.tripreport import (  # noqa: E402
    history_entry, load_history, render_html, save_history,
)
from simsteer.state import atomic_save_bytes  # noqa: E402
from simsteer.runtime.tripstats import from_jsonl  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("-o", "--out", type=Path, help="write the report here (default: stdout)")
    parser.add_argument("--history", type=Path,
                        help="history file whose earlier sessions fill the comparison table")
    parser.add_argument("--record", action="store_true",
                        help="after reporting, add this trip to the --history file")
    args = parser.parse_args(argv)
    if args.record and args.history is None:
        parser.error("--record needs --history")
    try:
        stats = from_jsonl(args.recording)
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(2, "A numeric run log or incident recording is required; replay clips with --log-jsonl run.jsonl first.\n")
    earlier = load_history(args.history) if args.history else []
    page = render_html(stats, earlier)
    if args.out is None:
        sys.stdout.write(page)
    elif not atomic_save_bytes(args.out, page.encode("utf-8")):
        parser.exit(2, "The report could not be written.\n")
    if args.record and not save_history(
            args.history, earlier + [history_entry(stats, datetime.now(timezone.utc))]):
        parser.exit(2, "The history could not be saved.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
