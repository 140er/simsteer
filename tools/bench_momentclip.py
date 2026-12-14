"""Measure what `MomentRing` costs the control loop.

Pushes 1280x720 frames (and telemetry) at 20 Hz for `--seconds` and prints
the time `push_frame` takes on the calling thread (mean, p50, p99, max),
dropped frames, and ring memory at steady state. The target is a mean
under 1 ms: encoding happens on the ring's worker thread.

    python tools/bench_momentclip.py --seconds 30           # road-like frames
    python tools/bench_momentclip.py --seconds 30 --noisy   # worst case: white noise
"""

from __future__ import annotations

import argparse
import resource
import sys
import time

import numpy as np

from simsteer.runtime.momentclip import MomentRing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--noisy", action="store_true",
                    help="white-noise frames, which JPEG compresses worst")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    if args.noisy:
        base = rng.integers(0, 255, (args.height, args.width, 3), dtype=np.uint8)
    else:
        # Smooth gradients plus mild noise, closer to a road scene's JPEG size.
        yy, xx = np.mgrid[0:args.height, 0:args.width]
        base = np.stack([(xx * 255 // args.width), (yy * 255 // args.height),
                         ((xx + yy) * 127 // (args.width + args.height))], -1)
        base = (base + rng.integers(0, 12, base.shape)).clip(0, 255).astype(np.uint8)
    frames = [np.roll(base, 13 * k, axis=1).copy() for k in range(8)]

    ring = MomentRing(enabled=True)
    period = 1.0 / args.hz
    n = int(args.seconds * args.hz)
    costs = []
    start = time.perf_counter()
    for i in range(n):
        t = i * period
        t0 = time.perf_counter()
        ring.push_frame(t, frames[i % len(frames)])
        costs.append(time.perf_counter() - t0)
        ring.push_telemetry(t, {"speed_mps": 20.0, "yaw_rate_rad_s": 0.01,
                                "wheel_angle_rad": 0.002, "game_steer": 0.0,
                                "user_steer": 0.0})
        delay = start + (i + 1) * period - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
    ring.flush()
    ms = np.asarray(costs) * 1000.0
    s = ring.stats()
    print(f"{n} frames {args.width}x{args.height} at {args.hz:g} Hz")
    print(f"push_frame ms: mean {ms.mean():.3f}  p50 {np.percentile(ms, 50):.3f}  "
          f"p99 {np.percentile(ms, 99):.3f}  max {ms.max():.3f}")
    print(f"dropped {s['dropped']}  encode errors {s['encode_errors']}")
    print(f"ring: {s['frames']} frames, {s['telemetry']} telemetry rows, "
          f"{s['bytes'] / 1e6:.1f} MB")
    if sys.platform != "win32":
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"peak process RSS {rss:.0f} MB (includes the test frames)")
    ring.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
