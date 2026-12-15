"""Per-segment steering quality, shared by the simulator and real run logs.

A drive is split into straights and three classes of curve by the
curvature of the road (the simulator) or the curvature driven (a log).
Each class reports how far the truck sat from the lane centre and how
much of the curvature it was asked for it delivered; straights also
report how busy the steering was.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KINDS = ("straight", "sweeping", "medium", "tight")
# Upper curvature bound (1/m) of straight, sweeping and medium.
KIND_BOUNDS = (1 / 1500., 1 / 400., 1 / 120.)
# A change of steering direction counts once the axis has moved this far
# the other way; smaller wiggles are quantisation, not corrections.
REVERSAL_AXIS = 0.004


@dataclass
class SegmentStats:
    seconds: float = 0.
    offset_rms_m: float = float("nan")
    offset_peak_m: float = float("nan")
    # Mean offset toward the outside of the bend; positive is under-steer.
    offset_outside_m: float = float("nan")
    commanded_k: float = float("nan")
    driven_k: float = float("nan")
    needed_k: float = float("nan")
    reversals_per_min: float = float("nan")
    steer_rate_rms: float = float("nan")    # axis per second


def classify(curvature) -> np.ndarray:
    """Index into KINDS for each curvature (1/m)."""
    return np.searchsorted(KIND_BOUNDS, np.abs(curvature), side="right")


def reversals(axis, threshold: float = REVERSAL_AXIS) -> int:
    """Direction changes of `axis` that travel at least `threshold`."""
    count, direction = 0, 0
    extreme = None
    for value in np.asarray(axis, dtype=float):
        if extreme is None:
            extreme = value
        elif direction >= 0 and value > extreme or direction <= 0 and value < extreme:
            if direction == 0 and abs(value - extreme) >= threshold:
                direction = 1 if value > extreme else -1
            if direction:
                extreme = value
        elif direction and abs(value - extreme) >= threshold:
            count += 1
            direction, extreme = -direction, value
    return count


def segment_stats(t, kind, offset, commanded_k, driven_k, axis, needed_k=None,
                  turn_sign=None) -> dict[str, SegmentStats]:
    """Statistics per kind. `offset` may hold NaN where it is unknown.

    `needed_k` is the road's curvature when it is known. `turn_sign` is
    the sign of `offset` that points to the inside of a positive-curvature
    bend; None when the log's conventions are not established."""
    t, kind = np.asarray(t, dtype=float), np.asarray(kind)
    offset, axis = np.asarray(offset, dtype=float), np.asarray(axis, dtype=float)
    commanded_k = np.asarray(commanded_k, dtype=float)
    driven_k = np.asarray(driven_k, dtype=float)
    dt = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.))
    out = {}
    for index, name in enumerate(KINDS):
        mask = kind == index
        stats = SegmentStats(seconds=float(dt[mask].sum()))
        out[name] = stats
        if not mask.any():
            continue
        seen = mask & np.isfinite(offset)
        if seen.any():
            stats.offset_rms_m = float(np.sqrt(np.mean(offset[seen] ** 2)))
            stats.offset_peak_m = float(np.max(np.abs(offset[seen])))
        if index:
            reference = driven_k if needed_k is None else np.asarray(needed_k, dtype=float)
            turn = np.sign(reference[mask])
            stats.commanded_k = float(np.mean(commanded_k[mask] * turn))
            stats.driven_k = float(np.mean(driven_k[mask] * turn))
            if needed_k is not None:
                stats.needed_k = float(np.mean(np.abs(reference[mask])))
            if turn_sign is not None and seen.any():
                stats.offset_outside_m = float(np.mean(
                    -turn_sign * offset[seen] * np.sign(reference[seen])))
        else:
            # Count within each unbroken stretch so a jump across a curve
            # is not read as a correction.
            edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
            count, squares, samples = 0, 0., 0
            for start, stop in zip(edges[::2], edges[1::2]):
                count += reversals(axis[start:stop])
                if stop - start > 1:
                    rate = np.diff(axis[start:stop]) / np.maximum(np.diff(t[start:stop]), 1e-6)
                    squares += float(rate @ rate)
                    samples += len(rate)
            if stats.seconds > 0:
                stats.reversals_per_min = 60. * count / stats.seconds
            if samples:
                stats.steer_rate_rms = float(np.sqrt(squares / samples))
    return out
