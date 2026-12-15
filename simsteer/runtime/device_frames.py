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


class DeviceFrames:
    def __init__(self, period: int = 3, wait_s: float = 0.1) -> None:
        self.period = period
        self.wait_s = wait_s
        self.done = False
        self._ctl = self._frames = None
        self._seq = 0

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
        # mode, period, phase (-1: let the plugin measure it), show_all
        struct.pack_into("<4i", self._ctl, 4, MODE_INTERLEAVE, self.period, -1, 0)

    def stop(self) -> None:
        if self._ctl is not None:
            struct.pack_into("<i", self._ctl, 4, MODE_OFF)
            self._ctl.close()
            self._ctl = None
        if self._frames is not None:
            self._frames.close()
            self._frames = None

    def grab(self) -> np.ndarray | None:
        assert self._frames is not None, "call start() first"
        deadline = time.monotonic() + self.wait_s
        while True:
            _, width, height, stride, seq, fmt, _ = _HEADER.unpack_from(self._frames, 0)
            if seq != self._seq and not seq & 1 and width > 0 and height > 0:
                data = self._frames[_HEADER.size:_HEADER.size + stride * height]
                # The plugin makes `seq` odd while it writes; a change means a torn read.
                if struct.unpack_from("<i", self._frames, 16)[0] == seq:
                    self._seq = seq
                    frame = np.frombuffer(data, np.uint8).reshape(height, stride // 4, 4)
                    order = [2, 1, 0] if fmt in _RGBA_FORMATS else [0, 1, 2]
                    return np.ascontiguousarray(frame[:, :width, order])
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.002)
