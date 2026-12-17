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
_HEADER = struct.Struct("<6iq")         # magic, width, height, stride, seq, format, qpc
_MAX_BYTES = 3840 * 2160 * 4
# DXGI formats whose bytes are R, G, B, A; the rest the game uses are B, G, R, A.
_RGBA_FORMATS = (27, 28, 29)
MODE_OFF, MODE_HOLD, MODE_INTERLEAVE = 0, 1, 2

CAMERA_DELAY = 2


class DeviceFrames:
    """Paced like `Capture`: one `grab()` per 20 Hz tick, the newest frame
    each time, and a frame that has not changed for `unchanged_ticks` ticks
    counts as no capture. Device frames arrive unevenly (one game frame in
    every few), so asking for a new one on every call would stop the output
    at each hitch."""

    def __init__(self, period: int = 3, target_fps: int = 20, unchanged_ticks: int = 5) -> None:
        self.period = period
        self.tick_s = 1.0 / target_fps
        self.unchanged_ticks = unchanged_ticks
        self.done = False
        self._ctl = self._frames = None
        self._seq = 0
        self._last = None
        self._unchanged = 0
        self._next_due = 0.0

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
        # mode, period, phase, show_all. The phase is the camera's delay in
        # presents: 2 as measured on ETS2 1.62. The plugin can measure it
        # (-1), but a measurement that comes out wrong puts the device's
        # picture on the screen and the cab in the frames, so it is pinned.
        struct.pack_into("<4i", self._ctl, 4, MODE_INTERLEAVE, self.period, CAMERA_DELAY, 0)
        self._next_due = time.monotonic()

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
            _, width, height, stride, seq, fmt, _ = _HEADER.unpack_from(self._frames, 0)
            if seq == self._seq or width <= 0 or height <= 0:
                return None
            if not seq & 1:
                data = self._frames[_HEADER.size:_HEADER.size + stride * height]
                # The plugin makes `seq` odd while it writes; a change means a torn read.
                if struct.unpack_from("<i", self._frames, 16)[0] == seq:
                    self._seq = seq
                    frame = np.frombuffer(data, np.uint8).reshape(height, stride // 4, 4)
                    order = [2, 1, 0] if fmt in _RGBA_FORMATS else [0, 1, 2]
                    return np.ascontiguousarray(frame[:, :width, order])
            time.sleep(0.001)
        return None

    def grab(self) -> np.ndarray | None:
        assert self._frames is not None, "call start() first"
        now = time.monotonic()
        if now < self._next_due:
            time.sleep(self._next_due - now)
        self._next_due = max(self._next_due + self.tick_s, time.monotonic() - self.tick_s)
        frame = self._read()
        if frame is not None:
            self._last, self._unchanged = frame, 0
        else:
            self._unchanged += 1
        if self._last is None or self._unchanged >= self.unchanged_ticks:
            return None
        return self._last
