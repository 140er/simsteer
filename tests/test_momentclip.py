from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from simsteer.runtime import momentclip
from simsteer.runtime.momentclip import MomentRing
from simsteer.runtime.replay import (
    ClipWriter, ReplayClock, ReplaySource, ReplayTelemetry,
)

FPS = 20.0


def _frame(i: int, w: int = 320, h: int = 180) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = (xx + 7 * i) % 256
    img[..., 1] = (yy * 2 + 3 * i) % 256
    img[..., 2] = (i * 8) % 256
    return img


def _sample(i: int) -> dict:
    return {"speed_mps": 20.0 + i * 0.1, "yaw_rate_rad_s": 0.01,
            "wheel_angle_rad": 0.002, "game_steer": 0.0, "user_steer": 0.0}


def _fill(ring: MomentRing, n: int, t0: float = 100.0) -> None:
    for i in range(n):
        t = t0 + i / FPS
        ring.push_frame(t, _frame(i))
        ring.push_telemetry(t, _sample(i))
        assert ring.flush()


@pytest.fixture
def ring():
    r = MomentRing(seconds=20.0, enabled=True, min_free_bytes=0, cooldown_s=0.0)
    yield r
    r.close()


def _replay_hashes(clip: Path) -> list[str]:
    clock = ReplayClock()
    out = []
    with ReplaySource(clip, clock) as src:
        while (img := src.grab()) is not None:
            out.append(hashlib.sha256(img.tobytes()).hexdigest())
    return out


def test_ring_evicts_by_seconds():
    r = MomentRing(seconds=1.0, enabled=True)
    try:
        _fill(r, 60)  # 3 s of frames at 20 Hz
        s = r.stats()
        assert s["frames"] == 21  # newest second, both ends included
        assert s["telemetry"] == 21
    finally:
        r.close()


def test_ring_evicts_by_frame_count():
    r = MomentRing(seconds=20.0, max_frames=5, enabled=True)
    try:
        _fill(r, 12)
        assert r.stats()["frames"] == 5
    finally:
        r.close()


def test_ring_evicts_by_bytes():
    r = MomentRing(seconds=20.0, enabled=True, max_bytes=40_000)
    try:
        _fill(r, 40)
        s = r.stats()
        assert 1 <= s["frames"] < 40
        assert s["bytes"] <= 40_000
    finally:
        r.close()


def test_byte_cap_keeps_at_least_one_frame():
    r = MomentRing(enabled=True, max_bytes=1)
    try:
        _fill(r, 3)
        assert r.stats()["frames"] == 1
    finally:
        r.close()


def test_stalled_worker_drops_oldest_and_counts(monkeypatch):
    gate = threading.Event()
    started = threading.Event()
    real = momentclip._encode_jpeg

    def slow(bgr, width, quality):
        started.set()
        gate.wait(5.0)
        return real(bgr, width, quality)

    monkeypatch.setattr(momentclip, "_encode_jpeg", slow)
    r = MomentRing(enabled=True)
    try:
        r.push_frame(0.0, _frame(0))
        assert started.wait(5.0)  # worker is stuck on frame 0
        n = momentclip.MAX_PENDING_FRAMES + 6
        t_start = time.perf_counter()
        for i in range(1, n + 1):
            r.push_frame(i / FPS, _frame(i))
        assert time.perf_counter() - t_start < 0.5  # pushes never wait
        assert r.stats()["dropped"] == 6
        assert r.stats()["pending"] == momentclip.MAX_PENDING_FRAMES
        gate.set()
        assert r.flush()
        # Frame 0 plus the newest pending frames survive, oldest were dropped.
        assert r.stats()["frames"] == 1 + momentclip.MAX_PENDING_FRAMES
    finally:
        gate.set()
        r.close()


def test_disabled_ring_retains_nothing(tmp_path):
    r = MomentRing()  # default off
    assert not r.enabled
    for i in range(200):
        r.push_frame(i / FPS, _frame(i))
        r.push_telemetry(i / FPS, _sample(i))
    assert r.stats() == {"frames": 0, "pending": 0, "telemetry": 0, "bytes": 0,
                         "dropped": 0, "encode_errors": 0}
    assert r._worker is None  # no thread was even started
    res = r.save(tmp_path, "ets2").result(1.0)
    assert not res.ok and res.reason == momentclip.REASON_DISABLED
    assert list(tmp_path.iterdir()) == []


def test_disabling_drops_what_was_held(ring):
    _fill(ring, 10)
    assert ring.stats()["frames"] == 10
    ring.enabled = False
    assert ring.stats()["bytes"] == 0 and ring.stats()["frames"] == 0
    ring.push_frame(9.0, _frame(0))
    assert ring.stats()["pending"] == 0


def test_save_round_trips_through_replay(tmp_path, ring):
    _fill(ring, 30, t0=1234.5)
    res = ring.save(tmp_path, "ets2", reason="hotkey").result(10.0)
    assert res.ok, res.reason
    assert res.path.parent == tmp_path and res.path.name.startswith("moment-")
    assert sorted(p.name for p in tmp_path.iterdir()) == [res.path.name]

    meta = json.loads((res.path / "clip.json").read_text())
    assert meta["game"] == "ets2" and meta["source"] == "moment"
    assert meta["frames"] == 30 and meta["reason"] == "hotkey"
    assert (meta["width"], meta["height"]) == (320, 180)

    clock = ReplayClock()
    times = []
    with ReplaySource(res.path, clock) as src:
        n = 0
        while (img := src.grab()) is not None:
            assert img.shape == (180, 320, 3)
            times.append(clock.now())
            n += 1
    assert n == 30
    assert times[0] == 0.0
    assert times == pytest.approx([i / FPS for i in range(30)], abs=1e-4)

    clock = ReplayClock()
    tel = ReplayTelemetry(res.path, clock)
    for i in (0, 7, 29):
        clock.advance_to(i / FPS)
        assert tel.available
        assert tel.speed_mps() == pytest.approx(20.0 + i * 0.1, abs=1e-5)


def test_saved_clip_replays_deterministically(tmp_path, ring):
    _fill(ring, 25)
    res = ring.save(tmp_path, "ets2").result(10.0)
    assert res.ok
    first, second = _replay_hashes(res.path), _replay_hashes(res.path)
    assert len(first) == 25 and first == second
    assert len(set(first)) == 25  # frames differ, order is meaningful


def test_save_state_is_copied(tmp_path, ring):
    data = tmp_path / "data"
    data.mkdir()
    (data / "calib.json").write_text("{}")
    (data / "ready.flag").write_text("")
    (data / "notes.txt").write_text("not state")
    _fill(ring, 3)
    res = ring.save(tmp_path / "clips", "ets2", data_dir=data).result(10.0)
    assert res.ok
    assert sorted(p.name for p in (res.path / "state").iterdir()) == [
        "calib.json", "ready.flag"]


def test_reason_is_not_free_form(tmp_path, ring):
    _fill(ring, 3)
    res = ring.save(tmp_path, "ets2", reason="C:\\Users\\someone\\secret").result(10.0)
    assert res.ok
    text = (res.path / "clip.json").read_text()
    assert "reason" not in json.loads(text) and "someone" not in text


def test_telemetry_before_first_frame_answers_for_it(tmp_path):
    r = MomentRing(enabled=True, min_free_bytes=0)
    try:
        r.push_telemetry(99.9, _sample(5))
        r.push_telemetry(100.2, _sample(9))
        r.push_frame(100.0, _frame(0))
        r.push_frame(100.3, _frame(1))
        r.push_telemetry(100.6, _sample(99))  # after the last frame
        assert r.flush()
        res = r.save(tmp_path, "ets2").result(10.0)
        assert res.ok
    finally:
        r.close()
    rows = [json.loads(line) for line in
            (res.path / "telemetry.jsonl").read_text().splitlines()]
    assert [row["t"] for row in rows] == [0.0, 0.2]
    assert rows[0]["speed_mps"] == pytest.approx(20.5)


def test_both_writers_produce_clips_that_load_identically(tmp_path, ring):
    imgs = [_frame(i) for i in range(10)]
    for i, img in enumerate(imgs):
        ring.push_frame(50.0 + i / FPS, img)
        ring.push_telemetry(50.0 + i / FPS, _sample(i))
        assert ring.flush()
    moment = ring.save(tmp_path / "m", "ets2").result(10.0).path

    w = ClipWriter(tmp_path / "w", game="ets2")
    for i, img in enumerate(imgs):
        w.write_frame(i / FPS, img)
        w.write_telemetry(i / FPS, _sample(i))
    w.close("moment")
    writer_clip = tmp_path / "w"

    for name in ("frames.jsonl", "telemetry.jsonl"):
        assert (moment / name).read_text() == (writer_clip / name).read_text()
    a = json.loads((moment / "clip.json").read_text())
    b = json.loads((writer_clip / "clip.json").read_text())
    assert a == b
    assert sorted(p.name for p in (moment / "frames").iterdir()) == sorted(
        p.name for p in (writer_clip / "frames").iterdir())
    assert len(_replay_hashes(moment)) == len(_replay_hashes(writer_clip)) == 10


def test_save_returns_immediately_with_a_slow_writer(tmp_path, ring, monkeypatch):
    _fill(ring, 5)
    release = threading.Event()
    real = momentclip.write_clip

    def slow(*a, **kw):
        release.wait(5.0)
        return real(*a, **kw)

    monkeypatch.setattr(momentclip, "write_clip", slow)
    t0 = time.perf_counter()
    handle = ring.save(tmp_path, "ets2")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05
    assert not handle.done()
    # one save at a time
    again = ring.save(tmp_path, "ets2").result(1.0)
    assert not again.ok and again.reason == momentclip.REASON_BUSY
    release.set()
    assert handle.result(10.0).ok


def test_cooldown_blocks_a_second_save(tmp_path):
    now = [1000.0]
    r = MomentRing(enabled=True, min_free_bytes=0, cooldown_s=30.0, clock=lambda: now[0])
    try:
        _fill(r, 3)
        assert r.save(tmp_path, "ets2").result(10.0).ok
        blocked = r.save(tmp_path, "ets2").result(1.0)
        assert not blocked.ok and blocked.reason == momentclip.REASON_COOLDOWN
        now[0] += 31.0
        assert r.save(tmp_path, "ets2").result(10.0).ok
        assert len([p for p in tmp_path.iterdir()]) == 2  # distinct folder names
    finally:
        r.close()


def test_empty_ring_does_not_save(tmp_path, ring):
    res = ring.save(tmp_path, "ets2").result(1.0)
    assert not res.ok and res.reason == momentclip.REASON_EMPTY
    assert list(tmp_path.iterdir()) == []


def test_disk_full_refuses_and_leaves_nothing(tmp_path, ring, monkeypatch):
    ring.min_free_bytes = 1024 ** 3
    monkeypatch.setattr(momentclip, "_free_bytes", lambda p: 10 * 1024 ** 2)
    _fill(ring, 5)
    res = ring.save(tmp_path / "clips", "ets2").result(10.0)
    assert not res.ok and res.reason == momentclip.REASON_DISK_LOW
    assert list((tmp_path / "clips").iterdir()) == []


def test_write_error_cleans_partial_folder(tmp_path, ring, monkeypatch):
    _fill(ring, 5)

    real_write = Path.write_bytes
    calls = []

    def flaky(self, data):  # fail halfway through the frames
        calls.append(self)
        if len(calls) == 3:
            raise OSError(28, "No space left on device", str(self))
        return real_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky)
    res = ring.save(tmp_path, "ets2").result(10.0)
    assert len(calls) == 3
    assert not res.ok and res.reason == momentclip.REASON_WRITE_FAILED
    assert str(tmp_path) not in res.reason
    assert list(tmp_path.iterdir()) == []  # no partial folder either


def test_out_dir_outside_root_is_refused(tmp_path):
    root = tmp_path / "clips"
    root.mkdir()
    r = MomentRing(enabled=True, min_free_bytes=0, root=root)
    try:
        _fill(r, 3)
        outside = r.save(tmp_path / "elsewhere", "ets2").result(10.0)
        assert not outside.ok and outside.reason == momentclip.REASON_OUTSIDE_ROOT
        assert not (tmp_path / "elsewhere").exists()
        sneaky = r.save(root / ".." / "elsewhere", "ets2").result(10.0)
        assert not sneaky.ok and sneaky.reason == momentclip.REASON_OUTSIDE_ROOT
        assert r.save(root / "sub", "ets2").result(10.0).ok
    finally:
        r.close()


def test_save_never_raises_on_bad_input(ring):
    _fill(ring, 2)
    handle = ring.save(object(), "ets2")  # not a path at all
    res = handle.result(1.0)
    assert not res.ok and res.reason == momentclip.REASON_WRITE_FAILED
