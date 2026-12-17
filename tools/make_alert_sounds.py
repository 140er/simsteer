"""Synthesize the SimSteer chimes and alert tones into `assets/`.

Seven original tones, written with the standard library only (`wave` +
`math`), so there is nothing to license and nothing to install. The output
is fully deterministic: no randomness, fixed sample rate, fixed envelopes.

Every file is 16-bit mono 44.1 kHz, under one second, and capped at
-12 dBFS (the quietest are lower) with a short fade in and out so there is
no click. A loud or long sound while driving is dangerous.

    engage          rising two-tone
    disengage       falling two-tone
    denied          low double buzz
    ready           soft chime
    alert_info      single soft tick
    alert_warning   two medium beeps
    alert_immediate three urgent beeps

    python tools/make_alert_sounds.py
    python tools/make_alert_sounds.py --out /tmp/sounds
"""

from __future__ import annotations

import argparse
import io
import math
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RATE = 44100
FADE_S = 0.004             # fade in/out on every note and on the whole file
FULL_SCALE = 32767


def _note(freq: float, dur: float, *, decay: float | None = None,
          harmonics: tuple[tuple[float, float], ...] = ()) -> list[float]:
    """A sine note (plus optional (multiple, gain) harmonics) with a short
    fade in/out. `decay` is the exponential time constant in seconds; None
    keeps the note flat."""
    n = int(dur * RATE)
    fade = max(1, int(FADE_S * RATE))
    out = []
    for i in range(n):
        t = i / RATE
        s = math.sin(2 * math.pi * freq * t)
        for mult, gain in harmonics:
            s += gain * math.sin(2 * math.pi * freq * mult * t)
        if decay is not None:
            s *= math.exp(-t / decay)
        s *= min(1.0, i / fade, (n - 1 - i) / fade)
        out.append(s)
    return out


def _silence(dur: float) -> list[float]:
    return [0.0] * int(dur * RATE)


def _seq(*parts: list[float]) -> list[float]:
    out: list[float] = []
    for p in parts:
        out.extend(p)
    return out


def _mix(a: list[float], b: list[float]) -> list[float]:
    n = max(len(a), len(b))
    a = a + [0.0] * (n - len(a))
    b = b + [0.0] * (n - len(b))
    return [x + y for x, y in zip(a, b)]


def _tones() -> dict[str, tuple[list[float], float]]:
    """name -> (samples, peak dBFS). Peaks never exceed -12 dBFS."""
    return {
        "engage": (_seq(_note(660, 0.11), _note(880, 0.16, decay=0.12)),
                   -14.0),
        "disengage": (_seq(_note(880, 0.11), _note(660, 0.16, decay=0.12)),
                      -14.0),
        "denied": (_seq(_note(150, 0.12, harmonics=((2, 0.5), (3, 0.3))),
                        _silence(0.06),
                        _note(150, 0.12, harmonics=((2, 0.5), (3, 0.3)))),
                   -13.0),
        "ready": (_mix(_note(1047, 0.7, decay=0.22),
                       _note(1568, 0.7, decay=0.16)),
                  -17.0),
        "alert_info": (_note(1200, 0.05, decay=0.015), -20.0),
        "alert_warning": (_seq(_note(880, 0.12), _silence(0.08),
                               _note(880, 0.12)),
                          -14.0),
        "alert_immediate": (_seq(_note(1760, 0.09), _silence(0.05),
                                 _note(1760, 0.09), _silence(0.05),
                                 _note(1760, 0.09)),
                            -12.5),
    }


def _to_wav(samples: list[float], peak_dbfs: float) -> bytes:
    peak = max(abs(s) for s in samples)
    gain = (10 ** (peak_dbfs / 20.0)) / peak
    pcm = bytearray()
    for s in samples:
        v = int(round(s * gain * FULL_SCALE))
        pcm += v.to_bytes(2, "little", signed=True)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(pcm))
    return buf.getvalue()


def render_all() -> dict[str, bytes]:
    """Every tone as the bytes of a .wav file, keyed by sound name."""
    return {name: _to_wav(samples, peak)
            for name, (samples, peak) in _tones().items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "assets")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in render_all().items():
        (args.out / f"{name}.wav").write_bytes(data)
        print(f"{name}.wav  {len(data)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
