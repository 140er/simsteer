"""Frames from the SimSteer device plugin instead of the screen (prototype).

The plugin (plugins/simsteer_device) builds one game frame in every few
with the windscreen device's camera, keeps it off the screen and writes
it to shared memory. This reads those frames, so the screen can show the
cab while SimSteer drives on the device's view.

Same shape as `Capture`: a context manager whose `grab()` returns the
newest BGR frame, or None when none arrived since the last call.
"""

from __future__ import annotations

import mmap
import struct
import time

import numpy as np

CTL_NAME = "Local\\SimSteerDeviceCtl"
FRAME_NAME = "Local\\SimSteerDeviceFrame"
CTL_MAGIC = 0x43445353
# magic, width, height, stride, seq, format, qpc, and the game's simulation and render time (us)
_HEADER = struct.Struct("<6i3q")
_MAX_BYTES = 3840 * 2160 * 4
# DXGI formats whose bytes are R, G, B, A; the rest the game uses are B, G, R, A.
_RGBA_FORMATS = (27, 28, 29)
MODE_OFF, MODE_HOLD, MODE_INTERLEAVE = 0, 1, 2


def _qpc() -> tuple[int, callable]:
    """Ticks per second of the Windows performance counter, and a reader."""
    import ctypes
    kernel32 = ctypes.windll.kernel32
    hz, now = ctypes.c_int64(), ctypes.c_int64()
    kernel32.QueryPerformanceFrequency(ctypes.byref(hz))

    def read() -> int:
        kernel32.QueryPerformanceCounter(ctypes.byref(now))
        return now.value
    return hz.value, read


try:
    _QPC_HZ, _qpc_now = _qpc()
except AttributeError:                  # not Windows: no plugin either
    _QPC_HZ, _qpc_now = 1_000_000_000, time.perf_counter_ns

# The camera's delay in presents: 2 as measured on ETS2 1.62. The plugin can
# measure it (-1), but a measurement that comes out wrong puts the device's
# picture on the screen and the cab in the frames, so it is pinned.
CAMERA_DELAY = 2
MIN_PERIOD, MAX_PERIOD = 2, 8
HOOK_WARNING = ("The game renders extra frames for the device camera: about a third "
                "more at 60 FPS (80 rendered to show 60). On a PC that cannot render "
                "those, the frame rate you see drops.")
RETUNE_S = 2.0
# A frame is late, and the last one goes out again, this many ticks after the last.
LATE_TICKS = 1.5


def period_for(shown_fps: float, target_fps: float) -> int:
    """One device frame in this many game frames gives `target_fps` of them
    when the game shows `shown_fps`: at 60 shown and 20 wanted, one in 4."""
    return max(MIN_PERIOD, min(MAX_PERIOD, round(shown_fps / target_fps) + 1))


class DeviceFrames:
    """The game sets the pace: `grab()` waits for the next device frame and
    returns each one once, so the frames the model sees are as far apart
    as the game built them. The plugin is asked for one frame in every
    `period`, retuned from the game's frame rate to land near `target_fps`.

    Sampling a faster stream on SimSteer's own clock does not work: at 30
    device frames a second and 20 ticks, consecutive frames are 33 and 67 ms
    apart in turn, and the model reads that as a speed that jumps.

    A frame that does not come within a tick and a half of the last one is a gap: the last
    frame goes out again, and after `unchanged_ticks` of those, None, like
    `Capture` does for a picture that stopped."""

    def __init__(self, period: int | None = None, target_fps: int = 20,
                 unchanged_ticks: int = 5) -> None:
        self.fixed_period = period
        self.period = period or period_for(60.0, target_fps)
        self.target_fps = target_fps
        self.tick_s = 1.0 / target_fps
        self.unchanged_ticks = unchanged_ticks
        self.done = False
        # Of the last frame returned: ms since the plugin read it back, and
        # ms between it and the frame before. None for a repeated frame.
        self.frame_age_ms: float | None = None
        self.frame_gap_ms: float | None = None
        # Game time between it and the frame before, by the game's own clock.
        self.frame_sim_gap_ms: float | None = None
        self._ctl = self._frames = None
        self._seq = 0
        self._qpc = self._last_qpc = 0
        self._sim_us = self._last_sim_us = 0
        self._last = None
        self._unchanged = 0
        self._tuned_at = self._returned_at = 0.0
        self._tuned_presents = 0

    def __enter__(self) -> "DeviceFrames":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self) -> None:
        self._ctl = mmap.mmap(-1, 48, CTL_NAME)
        if struct.unpack_from("<i", self._ctl, 0)[0] != CTL_MAGIC:
            self._ctl.close()
            self._ctl = None
            raise RuntimeError("SimSteer device plugin is not loaded in the game")
        self._frames = mmap.mmap(-1, _HEADER.size + _MAX_BYTES, FRAME_NAME)
        # mode, period, phase, show_all
        struct.pack_into("<4i", self._ctl, 4, MODE_INTERLEAVE, self.period, CAMERA_DELAY, 0)
        self._tuned_at = time.monotonic()
        self._tuned_presents = self._presents()

    def _presents(self) -> int:
        return struct.unpack_from("<i", self._ctl, 24)[0]

    def _retune(self, now: float) -> None:
        """Follow the game's frame rate with the period."""
        elapsed = now - self._tuned_at
        if self.fixed_period or elapsed < RETUNE_S:
            return
        presents = self._presents()
        rate = (presents - self._tuned_presents) / elapsed
        self._tuned_at, self._tuned_presents = now, presents
        shown = rate * (self.period - 1) / self.period
        period = period_for(shown, self.target_fps)
        if shown > 10 and period != self.period:
            self.period = period
            struct.pack_into("<i", self._ctl, 8, period)

    def stop(self) -> None:
        if self._ctl is not None:
            struct.pack_into("<i", self._ctl, 4, MODE_OFF)
            self._ctl.close()
            self._ctl = None
        if self._frames is not None:
            self._frames.close()
            self._frames = None

    def _read(self) -> np.ndarray | None:
        """The newest complete frame if it is one not returned before."""
        for _ in range(3):
            _, width, height, stride, seq, fmt, qpc, sim_us, _ = _HEADER.unpack_from(self._frames, 0)
            if seq == self._seq or width <= 0 or height <= 0:
                return None
            if not seq & 1:
                data = self._frames[_HEADER.size:_HEADER.size + stride * height]
                # The plugin makes `seq` odd while it writes; a change means a torn read.
                if struct.unpack_from("<i", self._frames, 16)[0] == seq:
                    self._seq, self._qpc, self._sim_us = seq, qpc, sim_us
                    frame = np.frombuffer(data, np.uint8).reshape(height, stride // 4, 4)
                    order = [2, 1, 0] if fmt in _RGBA_FORMATS else [0, 1, 2]
                    return np.ascontiguousarray(frame[:, :width, order])
            time.sleep(0.001)
        return None

    def grab(self) -> np.ndarray | None:
        assert self._frames is not None, "call start() first"
        # Measured from the last return, so a late frame costs the loop no
        # more than a late tick of `Capture` does.
        deadline = max(self._returned_at + LATE_TICKS * self.tick_s, time.monotonic())
        frame = self._read()
        while frame is None and time.monotonic() < deadline:
            time.sleep(0.001)
            frame = self._read()
        self._returned_at = time.monotonic()
        self._retune(self._returned_at)
        if frame is None:
            self._unchanged += 1
            self.frame_age_ms = self.frame_gap_ms = self.frame_sim_gap_ms = None
            if self._last is None or self._unchanged >= self.unchanged_ticks:
                return None
            return self._last
        ticks_per_ms = _QPC_HZ / 1e3
        self.frame_age_ms = (_qpc_now() - self._qpc) / ticks_per_ms
        self.frame_gap_ms = (self._qpc - self._last_qpc) / ticks_per_ms if self._last_qpc else None
        self.frame_sim_gap_ms = (self._sim_us - self._last_sim_us) / 1e3 if self._last_sim_us else None
        self._last_qpc, self._last_sim_us = self._qpc, self._sim_us
        self._last, self._unchanged = frame, 0
        return frame
