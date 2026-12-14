"""Steering quality per segment class from `--log-jsonl` run logs.

    python tools/curve_report.py run.jsonl
    python tools/curve_report.py before/*.jsonl          # median over the runs
    python tools/curve_report.py run.jsonl --json out.json

Only frames driven by SimSteer count (engaged, telemetry present, a
fresh model output, above 5 m/s). The drive is split by the curvature
actually driven (yaw rate / speed, smoothed over a second) into
straights and sweeping, medium and tight bends, as in
simsteer/testing/lateral_metrics.py.

Per class: lateral offset from the lane lines (RMS, peak, and the mean
toward the outside of the bend, where positive is under-steer) and
commanded against driven curvature. Straights: steering reversals per
minute and steering-rate RMS.

It also prints what decides why bends are under-steered:

    model / telemetry speed   below 1, the plan lays too little yaw into
                              each second
    lane width                narrower than the road's lanes, the model's
                              lateral world is compressed and curvature
                              reads low by the same factor
    driven / commanded        below 1, the truck delivers less than asked
    wheel / driven            above 1, the tires slip or the wheelbase is
                              longer than configured

and the timing that could hide a bottleneck: model rate, frame interval
and its jitter, stage times, and the delay from command to response.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simsteer.testing.lateral_metrics import KINDS, classify, segment_stats  # noqa: E402

MIN_SPEED_MPS = 5.0
SMOOTH_S = 1.0
MAX_DELAY_S = 1.2


def column(rows, name) -> np.ndarray:
    return np.array([row[name] if isinstance(row.get(name), (int, float))
                     and not isinstance(row.get(name), bool) else np.nan for row in rows],
                    dtype=float)


def smooth(values: np.ndarray, t: np.ndarray, seconds: float) -> np.ndarray:
    step = float(np.median(np.diff(t))) if len(t) > 1 else .05
    width = max(1, int(round(seconds / max(step, 1e-3))))
    return np.convolve(np.pad(values, width, mode="edge"),
                       np.ones(width) / width, mode="same")[width:-width]


def response_delay(t, commanded, driven) -> tuple[float, float]:
    """Delay (s) at which the driven curvature best follows the command."""
    best = (math.nan, 0.)
    for delay in np.arange(0., MAX_DELAY_S + 1e-9, .05):
        usable = t - delay >= t[0]
        if usable.sum() < 40:
            break
        shifted = np.interp(t[usable] - delay, t, commanded)
        if np.std(shifted) <= 0 or np.std(driven[usable]) <= 0:
            continue
        corr = abs(float(np.corrcoef(shifted, driven[usable])[0, 1]))
        if corr > best[1]:
            best = (float(delay), corr)
    return best


def nanmedian(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else math.nan


def percentiles(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"p50": math.nan, "p95": math.nan}
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}


def analyse(path: Path, *, wheelbase_m: float = 4.0) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    all_t = column(rows, "t")
    fresh = [row.get("model_fresh") is not False for row in rows]
    report = {"file": str(path), "frames": len(rows), "timing": {
        "frame_interval_ms": percentiles(1000 * np.diff(all_t)),
        "model_hz": (sum(fresh) - 1) / max(all_t[-1] - all_t[0], 1e-6) if len(rows) > 1
        else math.nan,
        **{name: percentiles(column(rows, name))
           for name in ("cap_ms", "warp_ms", "model_ms", "ctrl_ms", "frame_ms")},
    }}
    speed = column(rows, "actual_speed_mps")
    keep = np.array([bool(row.get("engaged")) and row.get("telemetry") == "ok" and ok
                     for row, ok in zip(rows, fresh)]) & (speed >= MIN_SPEED_MPS)
    keep &= np.isfinite(column(rows, "actual_yaw_rad_s"))
    rows = [row for row, k in zip(rows, keep) if k]
    report["engaged_s"] = 0.
    if len(rows) < 40:
        return report
    t, speed = column(rows, "t"), column(rows, "actual_speed_mps")
    commanded = column(rows, "curvature")
    driven = column(rows, "actual_yaw_rad_s") / speed
    # The game's yaw sign is its own; bring it into the command's.
    if np.nansum(commanded * driven) < 0:
        driven = -driven
    kind = classify(smooth(driven, t, SMOOTH_S))
    stats = segment_stats(t, kind, column(rows, "lane_offset_m"), commanded, driven,
                          column(rows, "steer_axis"), turn_sign=1)
    report["engaged_s"] = float(sum(s.seconds for s in stats.values()))
    report["segments"] = {name: vars(s) for name, s in stats.items()}
    delay, correlation = response_delay(t, commanded, driven)
    report["timing"]["command_to_response_s"] = delay
    report["timing"]["command_to_response_corr"] = correlation

    bends = kind > 0
    wheel_k = np.tan(column(rows, "wheel_angle")) / wheelbase_m

    def ratio(top, bottom, mask):
        mask = mask & np.isfinite(top) & np.isfinite(bottom)
        return (float(np.sum(np.abs(top[mask])) / np.sum(np.abs(bottom[mask])))
                if mask.any() and np.sum(np.abs(bottom[mask])) > 0 else math.nan)

    def median(name, mask=slice(None)):
        return nanmedian(column(rows, name)[mask])

    report["cause"] = {
        "model_over_telemetry_speed": nanmedian(column(rows, "pose_vx") / speed),
        "plan_over_telemetry_speed": nanmedian(column(rows, "plan_speed_mps") / speed),
        "lane_width_m": median("lane_width_m"),
        "fov_h_deg": median("fov_h_deg"),
        "driven_over_commanded_in_bends": ratio(driven, commanded, bends),
        "wheel_over_driven_in_bends": ratio(wheel_k, driven, bends),
        "wheel_over_driven_by_speed": {
            f"{lo}-{lo + 5} m/s": ratio(wheel_k, driven, bends & (speed >= lo) & (speed < lo + 5))
            for lo in range(5, 30, 5)},
        "steer_authority": median("steer_authority"),
        "curve_gain_in_bends": median("curve_gain", bends),
        "understeer_ff_in_bends": median("understeer_ff", bends),
        "speed_mps": percentiles(speed),
    }
    return report


def flatten(report: dict, prefix="") -> dict:
    out = {}
    for key, value in report.items():
        if isinstance(value, dict):
            out.update(flatten(value, f"{prefix}{key}."))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[prefix + key] = float(value)
    return out


def median_report(reports: list[dict]) -> dict:
    flat = [flatten(r) for r in reports]
    keys = sorted(set().union(*flat))
    return {key: nanmedian([f.get(key, math.nan) for f in flat]) for key in keys}


def show(flat: dict, title: str) -> None:
    def get(key):
        return flat.get(key, math.nan)
    print(f"\n### {title}\n")
    print("| segment | seconds | offset RMS m | offset peak m | outside m "
          "| commanded 1/m | driven 1/m | driven / commanded | reversals /min "
          "| steer rate RMS /s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for kind in KINDS:
        p = f"segments.{kind}."
        if kind == "straight":
            tail = (f"| | | | | {get(p + 'reversals_per_min'):.1f} "
                    f"| {get(p + 'steer_rate_rms'):.4f} |")
        else:
            tail = (f"| {get(p + 'offset_outside_m'):+.2f} | {get(p + 'commanded_k'):.5f} "
                    f"| {get(p + 'driven_k'):.5f} "
                    f"| {get(p + 'driven_k') / get(p + 'commanded_k'):.2f} | | |")
        print(f"| {kind} | {get(p + 'seconds'):.0f} | {get(p + 'offset_rms_m'):.2f} "
              f"| {get(p + 'offset_peak_m'):.2f} {tail}")
    print()
    for key in sorted(k for k in flat if k.startswith(("cause.", "timing."))):
        print(f"{key:48s} {flat[key]:.4g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--wheelbase", type=float, default=4.0,
                        help="the controller's wheelbase_m (default 4.0)")
    parser.add_argument("--json", type=Path, help="write every report here")
    args = parser.parse_args()
    reports = [analyse(path, wheelbase_m=args.wheelbase) for path in args.logs]
    for report in reports:
        if "segments" not in report:
            print(f"\n{report['file']}: under two seconds of engaged driving, nothing to report")
        elif len(reports) == 1:
            show(flatten(report), report["file"])
    usable = [r for r in reports if "segments" in r]
    if len(usable) > 1:
        show(median_report(usable), f"median of {len(usable)} runs")
    if args.json:
        args.json.write_text(json.dumps(
            {"runs": reports, "median": median_report(usable) if usable else None}, indent=2))


if __name__ == "__main__":
    main()
