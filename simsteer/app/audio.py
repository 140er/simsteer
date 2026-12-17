"""Tiny audio helper for engagement chimes and the calibration-complete sound.

Files live in `bundle_dir()/assets/<name>.wav`. Default tones ship with the
app (`tools/make_alert_sounds.py` regenerates them); the user can drop in
their own to replace them. This module no-ops gracefully when a file is
missing, so callers never need to check.

Use short (under ~1 s), low-amplitude tones. Loud or long sounds while
driving are dangerous.
"""

from __future__ import annotations

import sys

from simsteer.paths import asset_path

# Every sound the app knows by name: the engagement and calibration chimes,
# then one tone per alert level (see `simsteer.app.alerts`).
ALERT_SOUNDS = {
    "info": "alert_info",
    "warning": "alert_warning",
    "immediate": "alert_immediate",
}
SOUNDS = ("engage", "disengage", "denied", "ready", *ALERT_SOUNDS.values())


def play(name: str) -> None:
    """Play `<bundle>/assets/<name>.wav` asynchronously. Silent no-op if
    the file is missing, if winsound is unavailable, or on play error."""
    p = asset_path(f"{name}.wav")
    if not p.exists():
        return
    if sys.platform != "win32":
        return
    try:
        import winsound
        winsound.PlaySound(str(p),
                           winsound.SND_FILENAME
                           | winsound.SND_ASYNC
                           | winsound.SND_NODEFAULT)
    except Exception:
        # Truly best-effort; never let an audio failure interrupt driving.
        pass


def play_alert(level) -> None:
    """Play the tone for an alert level: "info", "warning" or "immediate",
    or an `alerts.Level` (matched by name). Unknown levels are ignored."""
    name = ALERT_SOUNDS.get(str(getattr(level, "name", level)).lower())
    if name is not None:
        play(name)
