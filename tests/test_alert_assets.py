from __future__ import annotations

import array
import hashlib
import importlib.util
import math
import wave
from pathlib import Path

import pytest

from simsteer.app import audio

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
NAMES = ("engage", "disengage", "denied", "ready",
         "alert_info", "alert_warning", "alert_immediate")


def _load_generator():
    path = ROOT / "tools" / "make_alert_sounds.py"
    spec = importlib.util.spec_from_file_location("make_alert_sounds", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _info(path):
    with wave.open(str(path)) as w:
        frames = w.readframes(w.getnframes())
        pcm = array.array("h")
        pcm.frombytes(frames)
        return (w.getnchannels(), w.getsampwidth(), w.getframerate(),
                w.getnframes() / w.getframerate(), pcm)


def test_registry_lists_every_shipped_name():
    assert set(NAMES) == set(audio.SOUNDS)


@pytest.mark.parametrize("name", NAMES)
def test_asset_is_a_quiet_short_16bit_mono_wav(name):
    path = ASSETS / f"{name}.wav"
    assert path.is_file()
    channels, width, rate, seconds, pcm = _info(path)
    assert (channels, width, rate) == (1, 2, 44100)
    assert 0.0 < seconds < 1.0
    peak_dbfs = 20 * math.log10(max(abs(v) for v in pcm) / 32768)
    assert peak_dbfs <= -12.0
    # Fades: no click at either end.
    assert abs(pcm[0]) < 100 and abs(pcm[-1]) < 100


def test_assets_are_distinct():
    digests = {hashlib.sha256((ASSETS / f"{n}.wav").read_bytes()).hexdigest()
               for n in NAMES}
    assert len(digests) == len(NAMES)


def test_play_resolves_shipped_files():
    for name in NAMES:
        assert audio.asset_path(f"{name}.wav").is_file()


def test_generator_is_deterministic_and_covers_every_name():
    gen = _load_generator()
    first = gen.render_all()
    assert set(first) == set(NAMES)
    assert first == gen.render_all()


def test_generator_writes_files(tmp_path):
    gen = _load_generator()
    assert gen.main(["--out", str(tmp_path)]) == 0
    assert sorted(p.stem for p in tmp_path.glob("*.wav")) == sorted(NAMES)
