"""Keep the last seconds of a drive in memory and save them as a clip on request.

`MomentRing` is a bounded, in-memory ring of JPEG frames and telemetry
samples. `save()` writes the ring to a clip folder in the format described
in `simsteer.runtime.replay` (clip.json, frames/*.jpg, frames.jsonl,
telemetry.jsonl, state/), so the moment replays through `--source` and
`ReplaySource`/`ReplayTelemetry` read it like any recorded drive. Times are
re-based so the clip starts at 0.

Frames arrive already encoded by this ring, not by `ClipWriter`, which
encodes raw frames on write. The on-disk layout, constants and metadata
keys are shared with it; a test checks that both writers produce clips that
load identically.

Privacy
-------
* Off by default. Until `enabled` is True the ring keeps nothing: pushes
  return at once and no thread starts. Switching it off drops everything
  held.
* The ring holds only the frames the control loop pushes. The loop decides
  what is captured (and any cropping to the game window); this module adds
  nothing and never grabs the screen itself.
* clip.json carries what `ClipWriter` writes (format, game, frame count,
  size, fps) plus `source: "moment"` and, for known reasons only, a
  `reason` tag. No free-form text, user name, device id or path is stored.
  The optional `state/` folder is the same per-game state `ClipWriter`
  snapshots.
* Clips are written to a local folder under the root the caller gives and
  are never uploaded.

Cost and safety
---------------
Frames are downscaled and JPEG-encoded on a worker thread; `push_frame`
only queues a reference, so the control loop never blocks. Callers must not
change a frame after pushing it. The queue is bounded and drops the oldest
waiting frame when the worker falls behind (counted in `stats()`). The ring
is bounded by seconds, frame count and bytes. `save()` returns a handle
at once and writes on its own thread, one save at a time with a cooldown.
It refuses when free disk is low or the target is outside the root, writes
into a hidden temporary folder and renames it on success, so a failed save
leaves no partial clip. `save()` never raises; failures come back as a
result with a short generic reason.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from simsteer.runtime.replay import (
    CLIP_FORMAT, JPEG_QUALITY, RECORD_WIDTH, TELEMETRY_FIELDS,
    TELEMETRY_MAX_AGE_S,
)

DEFAULT_SECONDS = 20.0
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MIN_FREE_BYTES = 1024 ** 3
DEFAULT_COOLDOWN_S = 10.0
# Frames waiting for the encoder. Each holds a full capture frame, so keep
# this small; more than a few waiting means the encoder is behind.
MAX_PENDING_FRAMES = 4
# Rough size of one telemetry row in memory, counted against the byte cap.
TELEMETRY_ROW_BYTES = 256
TELEMETRY_MAX_HZ = 120.0
# Reason tags allowed into clip.json. Anything else is dropped, so a
# caller can never write free-form text there.
REASONS = frozenset({"hotkey", "incident"})
CLIP_PREFIX = "moment-"

REASON_DISABLED = "disabled"
REASON_EMPTY = "nothing to save"
REASON_BUSY = "save in progress"
REASON_COOLDOWN = "cooldown"
REASON_OUTSIDE_ROOT = "folder outside allowed root"
REASON_DISK_LOW = "not enough free disk"
REASON_WRITE_FAILED = "write failed"


def _free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def _encode_jpeg(bgr: np.ndarray, width: int,
                 quality: int) -> tuple[bytes, tuple[int, int]]:
    h, w = bgr.shape[:2]
    if w > width:
        bgr = cv2.resize(bgr, (width, round(h * width / w)),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes(), (bgr.shape[1], bgr.shape[0])


@dataclass(frozen=True)
class _Frame:
    t: float
    jpeg: bytes
    size: tuple[int, int]


@dataclass(frozen=True)
class MomentResult:
    """Outcome of a save. `path` is the clip folder on success."""
    ok: bool
    reason: str = ""
    path: Path | None = None
    frames: int = 0
    duration_s: float = 0.0


class MomentSave:
    """Handle for a save in progress. `result()` waits for the outcome."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._result: MomentResult | None = None

    def _finish(self, result: MomentResult) -> None:
        self._result = result
        self._event.set()

    def done(self) -> bool:
        return self._event.is_set()

    def result(self, timeout: float | None = None) -> MomentResult | None:
        """The outcome, or None if it is not ready within `timeout`."""
        self._event.wait(timeout)
        return self._result


def _refused(reason: str) -> MomentSave:
    handle = MomentSave()
    handle._finish(MomentResult(False, reason))
    return handle


def write_clip(dest: Path, frames: list[_Frame], telemetry: list[tuple[float, dict]],
               game: str, reason: str = "", data_dir: Path | None = None) -> dict:
    """Write the clip layout for already-encoded frames into the folder `dest`.

    Mirrors `ClipWriter`: same files, same rounding, same metadata keys.
    Times are shifted so the first frame is at 0."""
    t0 = frames[0].t
    t_last = frames[-1].t
    (dest / "frames").mkdir(parents=True)
    with (dest / "frames.jsonl").open("w", encoding="utf-8") as f:
        for i, fr in enumerate(frames):
            (dest / "frames" / f"{i:06d}.jpg").write_bytes(fr.jpeg)
            f.write(json.dumps({"i": i, "t": round(fr.t - t0, 4)}) + "\n")
    # The newest sample before the first frame still answers for it, as
    # replay holds the latest sample at or before the frame's time.
    rows: list[tuple[float, dict]] = []
    before = [r for r in telemetry if r[0] < t0]
    if before and t0 - before[-1][0] <= TELEMETRY_MAX_AGE_S:
        rows.append((t0, before[-1][1]))
    rows.extend(r for r in telemetry if t0 <= r[0] <= t_last)
    with (dest / "telemetry.jsonl").open("w", encoding="utf-8") as f:
        for t, sample in rows:
            row = {"t": round(t - t0, 4)}
            row.update({k: (None if sample.get(k) is None
                            else round(float(sample[k]), 6))
                        for k in TELEMETRY_FIELDS})
            f.write(json.dumps(row) + "\n")
    if data_dir is not None:
        state = dest / "state"
        state.mkdir()
        for p in [*data_dir.glob("*.json"), *data_dir.glob("*.flag")]:
            shutil.copy2(p, state / p.name)
    duration = t_last - t0
    meta = {
        "format": CLIP_FORMAT,
        "source": "moment",
        "game": game,
        "frames": len(frames),
        "duration_s": round(duration, 3),
        "fps": round((len(frames) - 1) / duration, 3) if duration > 0 else 20.0,
        "width": frames[-1].size[0],
        "height": frames[-1].size[1],
    }
    if reason in REASONS:
        meta["reason"] = reason
    (dest / "clip.json").write_text(json.dumps(meta, indent=2) + "\n",
                                    encoding="utf-8")
    return meta


class MomentRing:
    """Last `seconds` of frames and telemetry, saved on request.

    `root` is the folder clips may be written under; without it `save()`
    allows only its own `out_dir`. Pass `clock` to control the cooldown in
    tests."""

    def __init__(self, seconds: float = DEFAULT_SECONDS, max_frames: int | None = None,
                 jpeg_quality: int = JPEG_QUALITY, width: int = RECORD_WIDTH,
                 *, enabled: bool = False, max_bytes: int = DEFAULT_MAX_BYTES,
                 min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
                 cooldown_s: float = DEFAULT_COOLDOWN_S, root: str | Path | None = None,
                 clock=time.monotonic) -> None:
        self.seconds = seconds
        self.max_frames = max_frames if max_frames is not None else int(seconds * 30) + 1
        self.jpeg_quality = jpeg_quality
        self.width = width
        self.max_bytes = max_bytes
        self.min_free_bytes = min_free_bytes
        self.cooldown_s = cooldown_s
        self.root = None if root is None else Path(root).expanduser()
        self._clock = clock
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._pending: deque[tuple[float, np.ndarray]] = deque()
        self._frames: deque[_Frame] = deque()
        self._telemetry: deque[tuple[float, dict]] = deque()
        self._frame_bytes = 0
        self._enabled = False
        self._closed = False
        self._worker: threading.Thread | None = None
        self._saving = False
        self._encoding = False
        self._last_save: float | None = None
        self.dropped = 0
        self.encode_errors = 0
        self.enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        with self._lock:
            self._enabled = bool(value) and not self._closed
            if not self._enabled:
                self._pending.clear()
                self._frames.clear()
                self._telemetry.clear()
                self._frame_bytes = 0

    def push_frame(self, t: float, bgr: np.ndarray) -> None:
        """Queue a frame for encoding. Never blocks and never raises."""
        if not self._enabled:
            return
        with self._lock:
            if not self._enabled:
                return
            if len(self._pending) >= MAX_PENDING_FRAMES:
                self._pending.popleft()
                self.dropped += 1
            self._pending.append((t, bgr))
            if self._worker is None:
                self._worker = threading.Thread(target=self._encode_loop, daemon=True,
                                                name="moment-encoder")
                self._worker.start()
            self._wake.notify()

    def push_telemetry(self, t: float, sample: dict) -> None:
        """Keep one telemetry sample (the `TELEMETRY_FIELDS` of `sample`)."""
        if not self._enabled:
            return
        row = {k: sample.get(k) for k in TELEMETRY_FIELDS}
        with self._lock:
            if not self._enabled:
                return
            self._telemetry.append((t, row))
            while (self._telemetry[0][0] < t - self.seconds
                   or len(self._telemetry) > max(1, int(self.seconds * TELEMETRY_MAX_HZ))):
                self._telemetry.popleft()
            self._evict_bytes()

    def _encode_loop(self) -> None:
        while True:
            with self._lock:
                while not self._pending and not self._closed:
                    self._wake.wait()
                if self._closed:
                    return
                t, bgr = self._pending.popleft()
                self._encoding = True
            try:
                jpeg, size = _encode_jpeg(bgr, self.width, self.jpeg_quality)
            except Exception:
                jpeg = None
            with self._lock:
                self._encoding = False
                if jpeg is None:
                    self.encode_errors += 1
                elif self._enabled:
                    self._frames.append(_Frame(t, jpeg, size))
                    self._frame_bytes += len(jpeg)
                    while (len(self._frames) > self.max_frames
                           or self._frames[0].t < t - self.seconds):
                        self._drop_oldest_frame()
                    self._evict_bytes()
                self._wake.notify_all()

    def _drop_oldest_frame(self) -> None:
        self._frame_bytes -= len(self._frames.popleft().jpeg)

    def _evict_bytes(self) -> None:
        # Called with the lock held. Frames are the bulk; keep at least one.
        while (self._frame_bytes + len(self._telemetry) * TELEMETRY_ROW_BYTES
               > self.max_bytes and len(self._frames) > 1):
            self._drop_oldest_frame()

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until every queued frame is encoded. True if the queue emptied."""
        with self._lock:
            return self._wake.wait_for(
                lambda: not self._pending and not self._encoding, timeout)

    def stats(self) -> dict:
        with self._lock:
            return {
                "frames": len(self._frames),
                "pending": len(self._pending),
                "telemetry": len(self._telemetry),
                "bytes": self._frame_bytes + len(self._telemetry) * TELEMETRY_ROW_BYTES,
                "dropped": self.dropped,
                "encode_errors": self.encode_errors,
            }

    def close(self) -> None:
        """Drop everything and stop the encoder thread."""
        with self._lock:
            self._closed = True
            self._enabled = False
            self._pending.clear()
            self._frames.clear()
            self._telemetry.clear()
            self._frame_bytes = 0
            self._wake.notify_all()

    def save(self, out_dir: str | Path, game: str, data_dir: str | Path | None = None,
             reason: str = "") -> MomentSave:
        """Save what the ring holds as `<out_dir>/moment-<UTC timestamp>`.

        Returns at once; the clip is written on its own thread. Never raises:
        a refusal or failure shows up in the handle's result."""
        try:
            return self._start_save(Path(out_dir).expanduser(), game,
                                    None if data_dir is None else Path(data_dir),
                                    reason)
        except Exception:
            return _refused(REASON_WRITE_FAILED)

    def _start_save(self, out_dir: Path, game: str, data_dir: Path | None,
                    reason: str) -> MomentSave:
        with self._lock:
            if not self._enabled:
                return _refused(REASON_DISABLED)
            if self._saving:
                return _refused(REASON_BUSY)
            now = self._clock()
            if (self._last_save is not None
                    and now - self._last_save < self.cooldown_s):
                return _refused(REASON_COOLDOWN)
            frames = list(self._frames)
            telemetry = list(self._telemetry)
            if not frames:
                return _refused(REASON_EMPTY)
            self._saving = True
        handle = MomentSave()
        try:
            threading.Thread(target=self._save_worker, name="moment-saver", daemon=True,
                             args=(handle, out_dir, game, data_dir, reason, frames,
                                   telemetry)).start()
        except Exception:
            with self._lock:
                self._saving = False
            return _refused(REASON_WRITE_FAILED)
        return handle

    def _save_worker(self, handle: MomentSave, out_dir: Path, game: str,
                     data_dir: Path | None, reason: str, frames: list[_Frame],
                     telemetry: list[tuple[float, dict]]) -> None:
        try:
            result = self._save(out_dir, game, data_dir, reason, frames, telemetry)
        except Exception:
            result = MomentResult(False, REASON_WRITE_FAILED)
        finally:
            with self._lock:
                self._saving = False
                # Only a clip that was written starts the cooldown, so a
                # refused or failed save can be retried at once.
                if result.ok:
                    self._last_save = self._clock()
        handle._finish(result)

    def _save(self, out_dir: Path, game: str, data_dir: Path | None, reason: str,
              frames: list[_Frame], telemetry: list[tuple[float, dict]]) -> MomentResult:
        root = (self.root or out_dir).resolve()
        if not out_dir.resolve().is_relative_to(root):
            return MomentResult(False, REASON_OUTSIDE_ROOT)
        out_dir.mkdir(parents=True, exist_ok=True)
        estimate = sum(len(f.jpeg) for f in frames)
        if _free_bytes(out_dir) < self.min_free_bytes + estimate:
            return MomentResult(False, REASON_DISK_LOW)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        final = out_dir / f"{CLIP_PREFIX}{stamp}"
        n = 1
        while final.exists():
            n += 1
            final = out_dir / f"{CLIP_PREFIX}{stamp}-{n}"
        partial = out_dir / f".{final.name}.partial"
        try:
            meta = write_clip(partial, frames, telemetry, game, reason, data_dir)
            partial.rename(final)
        except Exception:
            shutil.rmtree(partial, ignore_errors=True)
            return MomentResult(False, REASON_WRITE_FAILED)
        return MomentResult(True, "", final, meta["frames"], meta["duration_s"])
