"""Benchmark the windowed loop's time per frame, render included.

`tools/replay_bench.py` replays headless, so it never runs the overlay,
the HUD or the window blit. This one runs the real `run()` loop with the
window open path: frames from a clip are scaled to a monitor-sized
capture, the OpenCV window calls are stubbed (no display needed), and
each frame's loop time is measured from the moment the source hands out
a frame until the loop asks for the next one.

By default the driving model is replaced by a playback of its own
recorded outputs (one untimed pass with the real ONNX models first), so
the numbers are the loop and render cost alone and do not depend on how
fast this host runs the model. `--real-model` times the real one.

    python tools/render_bench.py                       # working tree
    python tools/render_bench.py --trunk origin/main   # before and after
    python tools/render_bench.py --size 2560x1440 --view capture --trunk origin/main

Runs are interleaved between the revisions so drift on a shared host
hits both equally. Informational, not a gate.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The first frames include ORT warm-up and allocator growth.
WARMUP = 20
# Distinct frames kept in memory and cycled; a 4K frame is 25 MB.
POOL = 40
METRICS = ("loop_ms", "render_ms", "non_model_ms", "model_ms")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def worker(args: argparse.Namespace) -> int:
    """One timed run in this process, against the `simsteer` on sys.path.
    Prints one JSON line of per-run medians."""
    import cv2
    import numpy as np

    for name in ("namedWindow", "resizeWindow", "setWindowTitle", "imshow",
                 "destroyAllWindows"):
        setattr(cv2, name, lambda *a, **k: None)
    cv2.waitKey = lambda *a, **k: -1

    try:
        import customtkinter  # noqa: F401
    except ImportError:
        # The tuner window is off (`no_tuner`), so a host without Tk can
        # still import `loop` with the module stubbed.
        from unittest import mock
        sys.modules["customtkinter"] = mock.MagicMock()

    from simsteer.app.settings import Settings
    from simsteer.core.model import DrivingModel
    from simsteer.runtime.loop import run
    from simsteer.runtime.replay import ReplayClock, ReplayTelemetry

    clip = Path(args.clip)
    w, h = (int(v) for v in args.size.lower().split("x"))
    paths = sorted((clip / "frames").glob("*.jpg"))[:POOL]
    pool = [cv2.resize(cv2.imread(str(p)), (w, h), interpolation=cv2.INTER_LINEAR)
            for p in paths]

    class Source:
        """`Capture`'s interface over the in-memory pool. Hands out a
        fresh array per frame, like the live capture does."""

        def __init__(self, clock: ReplayClock) -> None:
            self.clock = clock
            self.done = False
            self.i = 0
            self.asked: list[float] = []
            self.handed: list[float] = []

        def __enter__(self):
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def grab(self):
            self.asked.append(time.perf_counter())
            frame = pool[self.i % len(pool)].copy()
            self.clock.advance_to(self.i / 20.0)
            self.i += 1
            self.handed.append(time.perf_counter())
            return frame

    class Keys:
        """Presses `v` once to switch to the capture view."""

        def __init__(self) -> None:
            self.pending = [ord("v")] if args.view == "capture" else []

        def poll(self) -> list[int]:
            pressed, self.pending = self.pending, []
            return pressed

    class Recorder:
        def __init__(self, model) -> None:
            self.model = model
            self.active_provider = model.active_provider
            self.policy_provider = model.policy_provider
            self.outputs: list = []

        def step(self, *a, **k):
            out = self.model.step(*a, **k)
            self.outputs.append(out)
            return out

    class Playback:
        active_provider = policy_provider = "playback"

        def __init__(self, outputs: list) -> None:
            self.outputs = iter(outputs)

        def step(self, *a, **k):
            return next(self.outputs)

    def one_run(model, headless: bool, log: str | None) -> Source:
        # A fresh state dir per pass, so both passes start uncalibrated.
        data = tempfile.mkdtemp(prefix="simsteer-bench-data-")
        os.environ["SIMSTEER_DATA_DIR"] = data
        try:
            settings = Settings.load()
            settings.no_gamepad = True
            settings.no_tuner = True
            settings.hud_mode = args.hud
            clock = ReplayClock()
            tel = ReplayTelemetry(clip, clock)
            src = Source(clock)
            rc = run(settings, "ets2", source=src, make_telemetry=lambda: tel,
                     clock=clock, keys=Keys(), model=model, headless=headless,
                     max_frames=args.frames, log_path=log, log_timing=True)
            assert rc == 0, rc
            return src
        finally:
            shutil.rmtree(data, ignore_errors=True)

    model = DrivingModel()
    if not args.real_model:
        rec = Recorder(model)
        one_run(rec, True, None)
        model = Playback(rec.outputs)
    with tempfile.TemporaryDirectory(prefix="simsteer-bench-log-") as tmp:
        log = str(Path(tmp) / "timing.jsonl")
        src = one_run(model, False, log)
        with open(log, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]

    # Frame i's loop time: from the source handing it out until the loop
    # asks for frame i+1. The last frame has no next ask.
    n = len(rows) - 1
    loop = np.array([src.asked[i + 1] - src.handed[i] for i in range(n)]) * 1e3
    pipeline = np.array([r["frame_ms"] - r["cap_ms"] for r in rows[:n]])
    model_ms = np.array([r["model_ms"] for r in rows[:n]])
    cols = {"loop_ms": loop, "render_ms": loop - pipeline,
            "non_model_ms": loop - model_ms, "model_ms": model_ms}
    print(json.dumps({k: {"p50": round(float(np.percentile(v[WARMUP:], 50)), 3),
                          "p95": round(float(np.percentile(v[WARMUP:], 95)), 3)}
                      for k, v in cols.items()}))
    return 0


def checkout(rev: str, tmp: Path) -> Path:
    if rev == ".":
        return ROOT
    sha = git("rev-parse", "--verify", f"{rev}^{{commit}}")
    tree = tmp / sha[:12]
    if not tree.exists():
        git("worktree", "add", "--detach", str(tree), sha)
    for onnx in (ROOT / "models").glob("*.onnx"):
        target = tree / "models" / onnx.name
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            target.symlink_to(onnx)
    return tree


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--head", default=".",
                    help="revision to measure (default: the working tree)")
    ap.add_argument("--trunk", default=None,
                    help="revision to compare against, e.g. origin/main")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--size", default="1920x1080",
                    help="capture size WxH the clip is scaled to")
    ap.add_argument("--view", choices=["model", "capture"], default="model")
    ap.add_argument("--hud", choices=["user", "dev"], default="user")
    ap.add_argument("--clip", type=Path, default=None,
                    help="clip folder (default: a fresh synthetic clip)")
    ap.add_argument("--real-model", action="store_true",
                    help="time the real ONNX models instead of a playback")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        return worker(args)

    if not any((ROOT / "models").glob("*.onnx")):
        print("no models; run python tools/fetch_model.py", file=sys.stderr)
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="simsteer-render-bench-"))
    try:
        clip = args.clip
        if clip is None:
            clip = tmp / "clip"
            subprocess.run([sys.executable, str(ROOT / "tools" / "make_synthetic_clip.py"),
                            "--out", str(clip), "--frames", str(args.frames)],
                           check=True, stdout=subprocess.DEVNULL)
        clip = clip.expanduser().resolve()
        revs = {"head": args.head}
        if args.trunk:
            revs = {"trunk": args.trunk, **revs}
        trees = {label: checkout(rev, tmp) for label, rev in revs.items()}

        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--clip", str(clip), "--frames", str(args.frames),
               "--size", args.size, "--view", args.view, "--hud", args.hud]
        if args.real_model:
            cmd.append("--real-model")
        results: dict[str, list[dict]] = {label: [] for label in trees}
        for run_i in range(args.runs):
            for label, tree in trees.items():
                # The worker script is the head's; `simsteer` is imported
                # from the tree under test.
                env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                       "PYTHONPATH": str(tree)}
                out = subprocess.run(cmd, cwd=tree, env=env, check=True,
                                     capture_output=True, text=True).stdout
                results[label].append(json.loads(out.strip().splitlines()[-1]))
                print(f"run {run_i + 1}/{args.runs} {label}: loop p50 "
                      f"{results[label][-1]['loop_ms']['p50']:.2f} ms", flush=True)

        model = "real" if args.real_model else "playback"
        print(f"\nsize {args.size}  view {args.view}  hud {args.hud}  model {model}  "
              f"frames {args.frames} x {args.runs} runs "
              f"(first {WARMUP} of each run dropped)")
        medians: dict[str, dict[str, float]] = {}
        for label, tree in trees.items():
            sha = "working tree" if tree == ROOT else tree.name
            print(f"\n{label} {sha}: median of {args.runs} runs (min .. max) "
                  "of each run's p50, and median p95")
            medians[label] = {}
            for k in METRICS:
                p50 = [r[k]["p50"] for r in results[label]]
                p95 = [r[k]["p95"] for r in results[label]]
                medians[label][k] = statistics.median(p50)
                print(f"  {k:13s} p50 {medians[label][k]:7.2f} "
                      f"({min(p50):.2f} .. {max(p50):.2f})   "
                      f"p95 {statistics.median(p95):7.2f}")
        if "trunk" in medians:
            print()
            for k in ("loop_ms", "render_ms", "non_model_ms"):
                a, b = medians["trunk"][k], medians["head"][k]
                print(f"  {k:13s} {a:7.2f} -> {b:7.2f} ms  ({a / b:.1f}x)")
        return 0
    finally:
        for tree in tmp.iterdir():
            if tree.is_dir() and (tree / ".git").exists():
                subprocess.run(["git", "worktree", "remove", "--force", str(tree)],
                               cwd=ROOT, capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
