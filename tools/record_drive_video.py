"""Record the game window and the SimSteer HUD to MP4 while SimSteer drives a scenario.

Windows only; `scripts/record_drive_video.ps1` starts SimSteer on a temp data
dir and calls this. Run from the repo root:

    python -m tools.record_drive_video --list
    python -m tools.record_drive_video --scenario lane_change --out-dir <clips-dir> \\
        --head-sha <sha> --jsonl <path to the --log-jsonl SimSteer is writing>

It presses INSERT to engage, waits for the log to say engaged, fires the
scenario's hotkeys on a timeline, disengages and writes next to the clip:

    <scenario>-<sha8>-<time>.mp4          game window left, SimSteer HUD right
    <scenario>-<sha8>-<time>.json         head sha, scenario, duration, result
    <scenario>-<sha8>-<time>.simsteer.jsonl   the SimSteer log of the take

Exit code: 0 ok, 2 setup problem, 3 never engaged, 4 disengaged before the end, 5 the take failed
its checks (wrong camera, frozen or stalled footage, a model that does not see the road).
It reads and writes no ETS2 folder and never opens a wheel or applies force.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SCENARIOS_PATH = Path(__file__).with_name("drive_scenarios.toml")
GAME_EXE = "eurotrucks2.exe"
# The overlay is "SimSteer overlay" until the loop retitles it "SimSteer <version> - <game>"; the tuner is just "SimSteer".
HUD_TITLE = "SimSteer "

# SimSteer's hotkeys are polled with GetAsyncKeyState, so they go in as virtual-key events that carry no
# scan code: SimSteer sees them and ETS2, which reads scan codes, does not (NumPad 4 and 6 turn its camera).
VIRTUAL_KEYS = {
    "insert": (0x2D, True), "home": (0x24, True), "end": (0x23, True),
    "pgup": (0x21, True), "pgdn": (0x22, True),
    "num4": (0x64, False), "num6": (0x66, False),
}
# The keys the take itself sends to the game go in as scan codes (name -> scan code).
SCAN_CODES = {"w": 0x11, "esc": 0x01, "lshift": 0x2A, "space": 0x39, "cam_cab": 0x02, "cam_device": 0x07}
# ETS2 selects its cameras with the number row; 6 is the bumper slot that the SimSteer device mod turns
# into the fixed windscreen camera SimSteer is calibrated on, 1 is the cab.
CAMERA_KEYS = {"device": "cam_device", "cab": "cam_cab"}
ENGAGE_KEY = "insert"

EXIT_OK, EXIT_SETUP, EXIT_NOT_ENGAGED, EXIT_DISENGAGED, EXIT_BOGUS = 0, 2, 3, 4, 5

# Arguments that would open a wheel, apply force or skip the engage gate.
# The device-camera hook keeps the cab on screen and costs frame rate; it stays opt-in for normal runs and
# a take must not turn it on.
_REFUSED_ARGS = ("--ffb-cap", "--force-engage", "--record", "--source", "--device-camera-hook",
                 "--device-camera-view")


@dataclass(frozen=True)
class Action:
    at_s: float
    key: str
    note: str = ""


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    save: str
    duration_s: float
    preroll_kph: float
    settings: dict
    actions: tuple[Action, ...]
    setup: str
    expect: str
    needs: str


def load_scenarios(path: Path = SCENARIOS_PATH) -> dict[str, Scenario]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)["scenario"]
    out: dict[str, Scenario] = {}
    for sid, s in raw.items():
        duration = float(s["duration_s"])
        actions = tuple(Action(float(a["at_s"]), a["key"], a.get("note", "")) for a in s.get("actions", []))
        for a in actions:
            if a.key not in VIRTUAL_KEYS or a.key == ENGAGE_KEY:
                raise ValueError(f"{sid}: unknown action key {a.key!r}")
            if not 0 <= a.at_s < duration:
                raise ValueError(f"{sid}: action at {a.at_s}s is outside 0..{duration}s")
        if list(actions) != sorted(actions, key=lambda a: a.at_s):
            raise ValueError(f"{sid}: actions must be in time order")
        preroll = float(s.get("preroll_kph", 0))
        if not 0 <= preroll <= 90:
            raise ValueError(f"{sid}: preroll_kph must be 0..90")
        out[sid] = Scenario(sid, s["title"], s["save"], duration, preroll, dict(s.get("settings", {})), actions,
                            s["setup"], s["expect"], s["needs"])
    return out


def check_simsteer_args(args: list[str]) -> None:
    """Refuse anything that could reach a physical wheel, force feedback or the engage gate."""
    for i, a in enumerate(args):
        if a.split("=")[0] in _REFUSED_ARGS:
            raise ValueError(f"refused SimSteer argument {a}")
        if a == "--device" and args[i + 1:i + 2] != ["gamepad"]:
            raise ValueError("only --device gamepad is allowed")
        if a.startswith("--device=") and a != "--device=gamepad":
            raise ValueError("only --device gamepad is allowed")


def check_out_dir(out_dir: Path, forbidden: list[Path]) -> Path:
    """The clip folder must not sit inside an ETS2 folder."""
    resolved = os.path.normcase(str(out_dir.resolve()))
    for root in forbidden:
        r = os.path.normcase(str(root.resolve()))
        if resolved == r or resolved.startswith(r.rstrip("\\/") + os.sep):
            raise ValueError(f"{out_dir} is inside {root}; record somewhere else")
    return out_dir


def clip_stem(scenario_id: str, head_sha: str, now: datetime) -> str:
    return f"{scenario_id}-{head_sha[:8]}-{now:%Y%m%d-%H%M%S}"


def ffmpeg_command(ffmpeg: str, width: int, height: int, fps: int, out: Path) -> list[str]:
    return [ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", "-crf", "25", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out)]


def find_ffmpeg(explicit: str | None) -> str:
    if explicit:
        if not Path(explicit).is_file():
            raise FileNotFoundError(f"ffmpeg not found at {explicit}")
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise FileNotFoundError(
            "ffmpeg not found: put it on PATH, pass -Ffmpeg, or `pip install imageio-ffmpeg`") from None


def compose(game, hud, max_width: int):
    """Game left, HUD right at the game's height, even dimensions, at most `max_width` wide."""
    import cv2
    import numpy as np

    frame = game
    if hud is not None:
        h = game.shape[0]
        w = max(2, round(hud.shape[1] * h / hud.shape[0]))
        frame = np.hstack([game, cv2.resize(hud, (w, h), interpolation=cv2.INTER_LINEAR)])
    height, width = frame.shape[:2]
    scale = min(1.0, max_width / width)
    width, height = int(width * scale) // 2 * 2, int(height * scale) // 2 * 2
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    return frame


class LogTail:
    """Reads the rows SimSteer appends to its --log-jsonl file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: list[dict] = []
        self._pos = 0
        self._partial = ""

    def poll(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            f.seek(self._pos)
            chunk = f.read()
            self._pos = f.tell()
        lines = (self._partial + chunk).split("\n")
        self._partial = lines.pop()
        new = []
        for line in lines:
            try:
                new.append(json.loads(line))
            except ValueError:
                continue
        self.rows += new
        return new


def engaged_seconds(rows: list[dict]) -> float:
    """Log time spent engaged: each row counts until the next row."""
    total = 0.0
    for a, b in zip(rows, rows[1:]):
        if a.get("engaged"):
            total += max(0.0, float(b["t"]) - float(a["t"]))
    return round(total, 2)


def next_actions(actions: tuple[Action, ...], fired: int, elapsed_s: float) -> list[Action]:
    """The actions after the first `fired` that are due at `elapsed_s` since engaging."""
    due = []
    for a in actions[fired:]:
        if a.at_s > elapsed_s:
            break
        due.append(a)
    return due


# ---- Is it the right camera and real driving? ---------------------------------------------

# Two regions of the game picture, each as (x0, x1, y0, y1) in fractions. In the cab the lower centre is
# the dash and wheel and the top band is the roof and windscreen frame, so both are dark; from the device
# camera the lower centre is road and the top is sky. Shadows, underpasses and tunnels darken one of the
# two but not both, so a picture counts as the cab only when both are dark.
_LOW_MID = (0.30, 0.70, 0.62, 0.95)
_TOP_BAND = (0.20, 0.80, 0.05, 0.25)
CAB_DARK_MIN = 0.25      # at least this share dark in both regions: the cab is on screen
DEVICE_DARK_MAX = 0.10   # at most this share dark in one of them: no cab


def _dark_share(game, box) -> float:
    h, w = game.shape[:2]
    x0, x1, y0, y1 = box
    region = game[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return float((region.max(axis=2) < 70).mean())


def cab_fraction(game) -> float:
    """How much a game picture (BGR array) looks like the cab: the smaller of the dark shares of the
    lower centre and the top band. Cab 0.4 to 0.9, device camera 0.0 even in a tunnel or under a bridge."""
    return min(_dark_share(game, _LOW_MID), _dark_share(game, _TOP_BAND))


def classify_camera(fraction: float) -> str:
    if fraction >= CAB_DARK_MIN:
        return "cab"
    if fraction <= DEVICE_DARK_MAX:
        return "device"
    return "unclear"


@dataclass(frozen=True)
class Sample:
    """What a take keeps of one game picture: its cab fraction and a small grey copy."""
    t: float
    cab_fraction: float
    small: object


def make_sample(t: float, game) -> Sample:
    import cv2

    return Sample(t, cab_fraction(game), cv2.cvtColor(cv2.resize(game, (64, 36), interpolation=cv2.INTER_AREA),
                                                      cv2.COLOR_BGR2GRAY))


def _check(ok: bool, value, limit: str) -> dict:
    return {"ok": bool(ok), "value": value, "limit": limit}


def verify_take(rows: list[dict], samples: list[Sample], camera: str, duration_s: float) -> dict:
    """Checks that catch a take of the wrong camera or of footage that is not real driving.

    Every check carries its value and limit so a failed take says why. Rows are the SimSteer log rows
    of the take, samples the pictures kept every couple of seconds.
    """
    import numpy as np

    checks: dict[str, dict] = {}
    seen = [classify_camera(s.cab_fraction) for s in samples]
    other = "cab" if camera == "device" else "device"
    right = (sum(1 for c in seen if c == camera) / len(seen)) if seen else 0.0
    wrong = (sum(1 for c in seen if c == other) / len(seen)) if seen else 1.0
    checks["camera"] = _check(right >= 0.6 and wrong <= 0.1, {"right": round(right, 2), "wrong": round(wrong, 2)},
                              f"of {len(seen)} pictures >= 60% look like the {camera} camera and <= 10% like the {other}")

    eng = [r for r in rows if r.get("engaged")]
    t0 = eng[0]["t"] if eng else 0.0
    settled = [r for r in eng if r["t"] - t0 >= 3.0]
    speeds = [float(r.get("v_ego") or 0.0) for r in settled]
    median = float(np.median(speeds)) if speeds else 0.0
    checks["moving"] = _check(median * 3.6 >= 20, round(median * 3.6, 1), "median engaged speed >= 20 km/h")
    low = min(speeds) if speeds else 0.0
    checks["no_stall"] = _check(median > 0 and low >= 0.4 * median, round(low * 3.6, 1),
                                "slowest engaged moment >= 40% of the median (a crash or stop fails)")
    checks["engaged"] = _check(len({round(r["t"]) for r in eng}) >= 0.9 * duration_s, len(eng),
                               f"engaged rows cover >= 90% of {duration_s:g} s")
    checks["no_faults"] = _check(not any(r.get("output_fault") for r in settled),
                                 sum(1 for r in settled if r.get("output_fault")), "no output fault while engaged")
    ratios = sorted(r["pose_speed_mps"] / r["v_ego"] for r in settled
                    if r.get("pose_speed_mps") is not None and (r.get("v_ego") or 0) > 3)
    near = (sum(1 for x in ratios if 0.85 <= x <= 1.15) / len(ratios)) if ratios else 0.0
    checks["model_sees_the_road"] = _check(near >= 0.6, round(near, 2),
                                           "model speed within 15% of the game's on >= 60% of frames "
                                           "(a wrong camera or calibration reads it badly)")
    offs = [abs(r["lane_offset_m"]) for r in settled if r.get("lane_offset_m") is not None]
    valid = len(offs) / len(settled) if settled else 0.0
    rms = float(np.sqrt(np.mean(np.square(offs)))) if offs else 9.9
    checks["lanes_seen"] = _check(valid >= 0.4 and rms <= 0.6, {"valid": round(valid, 2), "rms_m": round(rms, 2)},
                                  "lane lines seen on >= 40% of frames, offset RMS <= 0.6 m")
    diffs = [float(np.abs(a.small.astype(float) - b.small.astype(float)).mean()) for a, b in zip(samples, samples[1:])]
    moving = (sum(1 for d in diffs if d > 2.0) / len(diffs)) if diffs else 0.0
    checks["not_frozen"] = _check(moving >= 0.8, round(moving, 2), "consecutive pictures differ on >= 80% of pairs")
    return {"passed": all(c["ok"] for c in checks.values()), "checks": checks}


# ---- Windows: windows, keys, capture -------------------------------------------------

def _user32():
    import ctypes
    return ctypes.WinDLL("user32", use_last_error=True)


def lower_priority() -> None:
    """Run below SimSteer and the game: the clip must not starve the loop, which disengages on low FPS."""
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass(ctypes.c_void_p(kernel32.GetCurrentProcess()), 0x00004000)  # BELOW_NORMAL


def set_dpi_aware() -> None:
    import ctypes
    try:
        _user32().SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass


def find_titled_client_rect(title: str) -> tuple[int, int, int, int] | None:
    """Client area (left, top, right, bottom) of the largest visible window whose title starts with `title`."""
    import ctypes
    from ctypes import wintypes

    user32 = _user32()
    found: list[tuple[int, tuple[int, int, int, int]]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        if not buf.value.startswith(title):
            return True
        client = wintypes.RECT()
        origin = wintypes.POINT(0, 0)
        if user32.GetClientRect(hwnd, ctypes.byref(client)) and user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            w, h = client.right, client.bottom
            if w >= 64 and h >= 64:
                found.append((w * h, (origin.x, origin.y, origin.x + w, origin.y + h)))
        return True

    user32.EnumWindows(visit, 0)
    return max(found)[1] if found else None


def describe_windows(title: str) -> list[str]:
    """Every top-level window whose title contains `title`, with state, for error messages."""
    import ctypes
    from ctypes import wintypes

    user32 = _user32()
    rows: list[str] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        if title in buf.value:
            r = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(r))
            rows.append(f"{buf.value!r} visible={bool(user32.IsWindowVisible(hwnd))} "
                        f"iconic={bool(user32.IsIconic(hwnd))} rect={r.left},{r.top},{r.right},{r.bottom}")
        return True

    user32.EnumWindows(visit, 0)
    return rows


def move_titled_window(title: str, x: int, y: int, w: int, h: int) -> bool:
    import ctypes
    from ctypes import wintypes

    user32 = _user32()
    moved = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        if user32.IsWindowVisible(hwnd) and buf.value.startswith(title):
            moved.append(bool(user32.MoveWindow(hwnd, x, y, w, h, True)))
        return True

    user32.EnumWindows(visit, 0)
    return any(moved)


def find_game_rect(exe: str) -> tuple[int, int, int, int] | None:
    """Game client area in virtual-desktop pixels. Only the primary monitor, where those match."""
    from simsteer.runtime.window import find_client_rect

    r = find_client_rect((exe,))
    return (r.left, r.top, r.right, r.bottom) if r is not None and r.on_primary else None


def key_event(key: str, up: bool) -> None:
    import ctypes
    from ctypes import wintypes

    class KI(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_void_p)]

    class INPUT(ctypes.Structure):
        class _U(ctypes.Union):
            _fields_ = [("ki", KI), ("pad", ctypes.c_byte * 32)]
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]

    if key in VIRTUAL_KEYS:
        vk, extended = VIRTUAL_KEYS[key]
        scan, flags = 0, (0x0001 if extended else 0)
    else:
        vk, scan, flags = 0, SCAN_CODES[key], 0x0008
    item = INPUT(type=1)
    item.ki = KI(vk, scan, flags | (0x0002 if up else 0), 0, None)
    _user32().SendInput(1, ctypes.byref(item), ctypes.sizeof(INPUT))


def press(key: str, hold_s: float = 0.06) -> None:
    key_event(key, up=False)
    time.sleep(hold_s)
    key_event(key, up=True)


def focus_game(exe: str) -> bool:
    """Bring the game's window to the foreground; the game only reads keys while it has focus."""
    import ctypes
    from ctypes import wintypes

    user32 = _user32()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    target: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = kernel32.OpenProcess(0x1000, False, pid.value)
        if handle:
            buf = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)) \
                    and os.path.basename(buf.value).lower() == exe.lower():
                target.append(hwnd)
            kernel32.CloseHandle(handle)
        return True

    user32.EnumWindows(visit, 0)
    if not target:
        return False
    hwnd = target[0]
    me = kernel32.GetCurrentThreadId()
    for _ in range(5):
        # Windows only lets a process take the foreground after an Alt key event, or while its input
        # is attached to the thread that has it.
        user32.keybd_event(0x12, 0, 0, 0)
        user32.keybd_event(0x12, 0, 2, 0)
        owner = user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), None)
        user32.AttachThreadInput(me, owner, True)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.AttachThreadInput(me, owner, False)
        if user32.GetForegroundWindow() == hwnd:
            return True
        time.sleep(0.3)
    return False


def telemetry_ok(tail: "LogTail", wait_s: float) -> bool:
    """True once a log row newer than this call says the game's telemetry is flowing."""
    start = len(tail.rows)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        time.sleep(0.2)
        tail.poll()
        if any(r.get("telemetry") == "ok" for r in tail.rows[start:]):
            return True
    return False


def ensure_running(tail: "LogTail", exe: str, settle_s: float = 6.0) -> None:
    """Focus the game and make sure it is not paused.

    ETS2 pauses and opens its quick info menu when it loses focus, and SimSteer's own windows take
    the focus at start; telemetry reads "ok" only while the game runs. If it does not, Esc closes
    the menu once. Esc opens that menu in a running game, so a second Esc puts things back before
    giving up.
    """
    if not focus_game(exe):
        raise RuntimeError(f"could not bring {exe} to the foreground")
    if telemetry_ok(tail, settle_s):
        return
    press("esc")
    if telemetry_ok(tail, settle_s):
        return
    press("esc")
    raise RuntimeError("no telemetry from the game with it in the foreground: is the SCS telemetry "
                       "plugin installed in ETS2 and did you accept its SDK prompt?")


def select_camera(sct, game_rect: tuple[int, int, int, int], camera: str, exe: str) -> dict:
    """Switch ETS2 to `camera` and prove from the picture that it took, or raise.

    The device camera is the bumper slot turned into a fixed windscreen camera by the SimSteer device
    mod; without that mod key 6 gives the stock bumper camera, which also shows no cab but is not the
    view SimSteer is calibrated on, so a calibrated state and the model-speed check still matter.
    """
    seen = []
    for _ in range(2):
        if not focus_game(exe):
            raise RuntimeError(f"could not bring {exe} to the foreground")
        press(CAMERA_KEYS[camera])
        time.sleep(1.5)
        fraction = cab_fraction(grab(sct, game_rect))
        seen.append(round(fraction, 3))
        if classify_camera(fraction) == camera:
            return {"requested": camera, "cab_fraction": seen}
    hint = ("is the SimSteer device mod (simsteer_device) active in the profile?" if camera == "device"
            else "is a menu open?")
    raise RuntimeError(f"the {camera} camera did not come on screen (cab fraction {seen}); {hint}")


def preroll(tail: "LogTail", target_kph: float, stall_s: float = 15.0) -> dict:
    """Roll a parked truck up to `target_kph` by holding W; returns what it took.

    A parked ETS2 truck has its engine off, the selector in N and, in a saved parked state, the
    parking brake on. Holding W starts the engine, Shift (gear up) moves the automatic selector from
    N to D (a second tap is harmless in D), and if the truck still does not move after a few seconds
    Space releases the parking brake. SimSteer is not engaged yet and none of this is filmed.
    """
    steps = {"parking_brake_toggled": False}
    key_event("w", up=False)
    try:
        time.sleep(1.5)
        for _ in range(2):
            press("lshift", 0.1)
            time.sleep(0.5)
        best, best_at, kph = 0.0, time.monotonic(), 0.0
        while kph < target_kph:
            time.sleep(0.1)
            tail.poll()
            last = tail.rows[-1] if tail.rows else {}
            kph = float(last.get("v_ego", 0.0)) * 3.6 if last.get("telemetry") == "ok" else 0.0
            if kph > best + 0.5:
                best, best_at = kph, time.monotonic()
                continue
            waited = time.monotonic() - best_at
            if not steps["parking_brake_toggled"] and best < 1.0 and waited > 4.0:
                press("space")
                steps["parking_brake_toggled"] = True
                best_at = time.monotonic()
            elif waited > stall_s:
                raise RuntimeError(f"truck stuck at {best:.0f} km/h while holding W (gear, brake or a menu?)")
    finally:
        key_event("w", up=True)
    steps["speed_kph"] = round(kph, 1)
    return steps


def grab(sct, rect: tuple[int, int, int, int]):
    import numpy as np

    left, top, right, bottom = rect
    shot = sct.grab({"left": left, "top": top, "width": right - left, "height": bottom - top})
    return np.asarray(shot)[:, :, :3].copy()


# ---- the take --------------------------------------------------------------------------

def record(scn: Scenario, args: argparse.Namespace, stem: str, tail: LogTail) -> dict:
    import mss

    out_dir = Path(args.out_dir)
    video = out_dir / f"{stem}.mp4"
    fps = args.fps
    info: dict = {"result": "setup_failed", "fired": []}

    game_rect = find_game_rect(args.game_exe)
    if game_rect is None:
        raise RuntimeError(f"no visible {args.game_exe} window on the primary monitor")
    if args.hud_move:
        move_titled_window(HUD_TITLE, *args.hud_move)
    hud_rect = find_titled_client_rect(HUD_TITLE)
    if hud_rect is None:
        raise RuntimeError(f"no visible '{HUD_TITLE}' window (is SimSteer running with the overlay?); "
                           f"windows named SimSteer: {describe_windows('SimSteer') or 'none'}")
    if _overlap(game_rect, hud_rect):
        raise RuntimeError("the SimSteer HUD overlaps the game window; put it on another monitor "
                           "or beside the game (-HudRect x,y,w,h)")
    info["game_window"], info["hud_window"] = list(game_rect), list(hud_rect)

    tail.rows.clear()
    ensure_running(tail, args.game_exe)
    ffmpeg = find_ffmpeg(args.ffmpeg)
    info["ffmpeg"] = (subprocess.run([ffmpeg, "-version"], capture_output=True, text=True).stdout.splitlines()
                      or [ffmpeg])[0]

    with mss.mss() as sct:
        info["camera"] = select_camera(sct, game_rect, args.camera, args.game_exe)
        frame = compose(grab(sct, game_rect), grab(sct, hud_rect), args.max_width)
        height, width = frame.shape[:2]
        info["resolution"] = [width, height]
        proc = subprocess.Popen(ffmpeg_command(ffmpeg, width, height, fps, video), stdin=subprocess.PIPE,
                                creationflags=0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        t0 = time.monotonic()
        frames = 0
        engage_pressed = engaged_at = end_at = None
        presses = 0
        fired = 0
        result = None
        last_rect_check = 0.0
        samples: list[Sample] = []
        next_sample = 0.0
        try:
            while True:
                now = time.monotonic() - t0
                if now - last_rect_check >= 1.0:
                    last_rect_check = now
                    game_rect = find_game_rect(args.game_exe) or game_rect
                    hud_rect = find_titled_client_rect(HUD_TITLE) or hud_rect
                game = grab(sct, game_rect)
                frame = compose(game, grab(sct, hud_rect), args.max_width)
                if now >= next_sample:
                    samples.append(make_sample(now, game))
                    next_sample = now + 2.0
                if frame.shape[:2] != (height, width):
                    import cv2
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                due = int(now * fps) + 1
                while frames < due:
                    proc.stdin.write(frame.tobytes())
                    frames += 1

                for row in tail.poll():
                    if engaged_at is None and engage_pressed is not None and row.get("engaged"):
                        engaged_at = now
                        end_at = now + scn.duration_s
                    elif engaged_at is not None and result is None and not row.get("engaged") and end_at is not None \
                            and now < end_at:
                        result = "disengaged_early"
                        end_at = now + args.tail_s

                if presses == 0 and now >= args.engage_after_s:
                    press(ENGAGE_KEY)
                    presses, engage_pressed = 1, now
                elif presses and engaged_at is None and now - engage_pressed > args.engage_retry_s:
                    if presses >= args.engage_attempts:
                        result = "not_engaged"
                        break
                    # A refused or dropped engage leaves the output off, so another INSERT can only engage.
                    press(ENGAGE_KEY)
                    presses, engage_pressed = presses + 1, now
                if engaged_at is not None and result is None:
                    for a in next_actions(scn.actions, fired, now - engaged_at):
                        press(a.key)
                        info["fired"].append({"at_s": a.at_s, "key": a.key, "note": a.note,
                                              "pressed_at_s": round(now - engaged_at, 2)})
                        fired += 1
                    if now >= end_at:
                        result = "ok"
                        end_at = now + args.tail_s
                if result is not None and end_at is not None:
                    if result == "ok" and tail.rows and tail.rows[-1].get("engaged") and not info.get("disengaged"):
                        press(ENGAGE_KEY)
                        info["disengaged"] = True
                    if now >= end_at:
                        break
                wait = t0 + frames / fps - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
        finally:
            # Never leave the pad engaged if the take dies.
            tail.poll()
            if tail.rows and tail.rows[-1].get("engaged") and not info.get("disengaged"):
                press(ENGAGE_KEY)
            proc.stdin.close()
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with {rc}")

    verification = verify_take(tail.rows, samples, args.camera, scn.duration_s) if result == "ok" else None
    if verification is not None and not verification["passed"]:
        result = "verification_failed"
    info.update(result=result or "aborted", verification=verification, engage_presses=presses, frames=frames, video_s=round(frames / fps, 2),
                engaged_s=engaged_seconds(tail.rows),
                telemetry_lost_rows=sum(1 for r in tail.rows if r.get("telemetry") == "lost"),
                output_fault_rows=sum(1 for r in tail.rows if r.get("output_fault")))
    return info


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _parse_rect(text: str) -> tuple[int, int, int, int]:
    x, y, w, h = (int(v) for v in text.split(","))
    return x, y, w, h


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the scenarios and exit")
    ap.add_argument("--print-settings", action="store_true",
                    help="print the saved-settings overrides of --scenario as JSON and exit")
    ap.add_argument("--scenario")
    ap.add_argument("--out-dir")
    ap.add_argument("--head-sha")
    ap.add_argument("--branch", default="")
    ap.add_argument("--pushed", action="store_true", help="the head is on a remote branch")
    ap.add_argument("--jsonl", help="the --log-jsonl file of the running SimSteer")
    ap.add_argument("--simsteer-args", default="", help="the arguments SimSteer was started with, for the log")
    ap.add_argument("--data-dir", default="", help="SIMSTEER_DATA_DIR of the run, for the log")
    ap.add_argument("--forbid", action="append", default=[], help="folder the clip must not be inside (repeatable)")
    ap.add_argument("--ffmpeg")
    ap.add_argument("--game-exe", default=GAME_EXE)
    ap.add_argument("--hud-move", type=_parse_rect, help="x,y,w,h to place the SimSteer overlay at")
    ap.add_argument("--camera", choices=sorted(CAMERA_KEYS), default="device",
                    help="ETS2 camera to record: the device camera SimSteer is calibrated on, or the cab")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--max-width", type=int, default=1600)
    ap.add_argument("--engage-after-s", type=float, default=4.0)
    ap.add_argument("--engage-retry-s", type=float, default=6.0)
    ap.add_argument("--engage-attempts", type=int, default=3)
    ap.add_argument("--tail-s", type=float, default=2.0)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    scenarios = load_scenarios()
    if args.list:
        for s in scenarios.values():
            print(f"{s.id:14} {s.title} [save {s.save}; needs {s.needs}; {s.duration_s:g}s]")
        return EXIT_OK
    if args.print_settings:
        if args.scenario not in scenarios:
            print(f"record_drive_video: unknown scenario {args.scenario!r}", file=sys.stderr)
            return EXIT_SETUP
        print(json.dumps(scenarios[args.scenario].settings))
        return EXIT_OK
    if sys.platform != "win32":
        print("record_drive_video: Windows only", file=sys.stderr)
        return EXIT_SETUP
    try:
        if args.scenario not in scenarios:
            raise ValueError(f"unknown scenario {args.scenario!r}; --list shows them")
        for need in ("out_dir", "head_sha", "jsonl"):
            if not getattr(args, need):
                raise ValueError(f"--{need.replace('_', '-')} is required")
        scn = scenarios[args.scenario]
        check_simsteer_args(shlex.split(args.simsteer_args, posix=False))
        out_dir = check_out_dir(Path(args.out_dir), [Path(p) for p in args.forbid])
        out_dir.mkdir(parents=True, exist_ok=True)
        set_dpi_aware()
        lower_priority()
        started = datetime.now().astimezone()
        stem = clip_stem(scn.id, args.head_sha, started)
        tail = LogTail(Path(args.jsonl))
        steps = None
        if scn.preroll_kph:
            ensure_running(tail, args.game_exe)
            steps = preroll(tail, scn.preroll_kph)
        info = record(scn, args, stem, tail)
        info["preroll"] = steps
    except (ValueError, RuntimeError, ImportError, OSError) as e:
        print(f"record_drive_video: {e}", file=sys.stderr)
        return EXIT_SETUP

    log_copy = out_dir / f"{stem}.simsteer.jsonl"
    shutil.copyfile(args.jsonl, log_copy)
    clip_log = {
        "scenario": scn.id, "title": scn.title, "save": scn.save, "expect": scn.expect, "needs": scn.needs,
        "head_sha": args.head_sha, "branch": args.branch, "pushed": args.pushed,
        "started_at": started.isoformat(timespec="seconds"), "fps": args.fps,
        "video": f"{stem}.mp4", "simsteer_log": log_copy.name, "simsteer_args": shlex.split(args.simsteer_args, posix=False),
        "data_dir": args.data_dir, "requested_camera": args.camera, **info,
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(clip_log, indent=2) + "\n", encoding="utf-8")
    print(f"{info['result']}: {out_dir / (stem + '.mp4')} ({info['video_s']} s, engaged {info['engaged_s']} s)")
    failed = [n for n, c in ((info.get("verification") or {}).get("checks") or {}).items() if not c["ok"]]
    if failed:
        print(f"record_drive_video: this take is not usable, failed checks: {', '.join(failed)} (see the .json)",
              file=sys.stderr)
    return {"ok": EXIT_OK, "not_engaged": EXIT_NOT_ENGAGED, "disengaged_early": EXIT_DISENGAGED,
            "verification_failed": EXIT_BOGUS}.get(info["result"], EXIT_SETUP)


if __name__ == "__main__":
    sys.exit(main())
