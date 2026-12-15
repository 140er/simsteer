"""Before/after steering quality on the closed-loop lateral simulator.

Drives the same road (straights, sweeping, medium and tight bends, left
and right) with each controller under several ways a real setup can be
off, and prints the median over `--seeds` runs per segment class:
lateral offset RMS and peak, driven over needed curvature, and on
straights the steering reversals per minute and steering-rate RMS.

Each run is two laps in one go; only the second is measured, so every
controller keeps whatever it learned on the first.

    python tools/lateral_bench.py                      # working tree only
    python tools/lateral_bench.py --trunk origin/V0.12 # trunk, trunk with
                                                       # Authority raised, head
    python tools/lateral_bench.py --trunk origin/V0.12 --json out.json

The simulator's road, truck and stand-in model are assumptions
(simsteer/testing/lateral_sim.py); use tools/curve_report.py on a real
`--log-jsonl` run for the same table from a drive.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simsteer.core.control import ControllerConfig, LateralController  # noqa: E402
from simsteer.testing.lateral_metrics import KINDS, segment_stats  # noqa: E402
from simsteer.testing.lateral_sim import (  # noqa: E402
    ROUTE, Perception, Plant, Road, live_learners, simulate,
)

SCENARIOS = {
    "nominal": {},
    "model reads speed 12% low": {"perception": {"speed_ratio": 0.88}},
    "lateral world reads 70%": {"perception": {"lateral_scale": 0.70}},
    "understeer, wheelbase 4.4 m": {"plant": {"understeer": 0.0006, "wheelbase_m": 4.4}},
}
RAISED_AUTHORITY = 1.5


def load_revision(rev: str):
    """ControllerConfig and LateralController as they are at `rev`."""
    def module(name: str) -> types.ModuleType:
        source = subprocess.check_output(
            ["git", "show", f"{rev}:simsteer/core/{name}.py"], cwd=ROOT, text=True)
        mod = types.ModuleType(f"simsteer.core.{name}")
        exec(compile(source, f"{rev}:{name}.py", "exec"), mod.__dict__)
        return mod

    current = sys.modules["simsteer.core.postprocess"]
    sys.modules["simsteer.core.postprocess"] = module("postprocess")
    try:
        control = module("control")
    finally:
        sys.modules["simsteer.core.postprocess"] = current
    return control.ControllerConfig, control.LateralController


def measure(config_cls, controller_cls, scenario: dict, seed: int, **config) -> dict:
    cfg = config_cls(**config)
    road = Road(ROUTE * 2)
    run = simulate(controller=cfg, lateral_controller=controller_cls,
                   plant=Plant(**scenario.get("plant", {})),
                   perception=Perception(**scenario.get("perception", {})),
                   road=road, seed=seed, on_frame=live_learners(cfg))
    lap2 = run.s >= road.length / 2
    stats = segment_stats(run.t[lap2], run.kind[lap2], run.offset[lap2],
                          run.commanded_k[lap2], run.driven_k[lap2], run.axis[lap2],
                          needed_k=run.road_k[lap2], turn_sign=1)
    return {kind: asdict(stats[kind]) for kind in KINDS}


def median(runs: list[dict]) -> dict:
    return {kind: {key: float(np.median([run[kind][key] for run in runs]))
                   for key in runs[0][kind]} for kind in KINDS}


def table(results: dict[str, dict]) -> str:
    lines = ["| controller | segment | offset RMS m | offset peak m | outside m "
             "| driven / needed | reversals /min | steer rate RMS /s |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, stats in results.items():
        for kind in KINDS:
            s = stats[kind]
            if kind == "straight":
                tail = f"| | | {s['reversals_per_min']:.1f} | {s['steer_rate_rms']:.4f} |"
            else:
                tail = (f"| {s['offset_outside_m']:+.2f} "
                        f"| {s['driven_k'] / s['needed_k']:.2f} | | |")
            lines.append(f"| {name} | {kind} | {s['offset_rms_m']:.2f} "
                         f"| {s['offset_peak_m']:.2f} {tail}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trunk", help="also measure the controller at this git revision")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--json", type=Path, help="write every median here")
    args = parser.parse_args()

    variants = [("head", ControllerConfig, LateralController, {})]
    if args.trunk:
        ref_cfg, ref_ctrl = load_revision(args.trunk)
        variants = [("trunk", ref_cfg, ref_ctrl, {}),
                    (f"trunk, Authority {RAISED_AUTHORITY}", ref_cfg, ref_ctrl,
                     {"steer_authority": RAISED_AUTHORITY})] + variants
    out = {}
    for scenario_name, scenario in SCENARIOS.items():
        out[scenario_name] = {
            name: median([measure(cfg, ctrl, scenario, seed, **config)
                          for seed in range(args.seeds)])
            for name, cfg, ctrl, config in variants}
        print(f"\n### {scenario_name}  (median of {args.seeds})\n")
        print(table(out[scenario_name]))
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
