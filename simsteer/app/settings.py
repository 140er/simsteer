"""Persistent user-facing settings — the bits a non-technical user
should be able to change without a terminal.

CLI flags still win for the current run (so a dev can `--device wheel`
to override their saved setting), but anything the user picks in the
tuner's Setup tab lands here and applies on the next launch.

Lives in the per-user data directory (via `simsteer.paths.data_dir()`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import get_type_hints

from simsteer.paths import data_dir
from simsteer.state import snapshot_exists, atomic_save_json, loaded_value as _loaded_value, read_json_object, state_warning


_SETTINGS_FILE = "settings.json"

# Numeric fields with an inclusive (min, max) range; a stored value
# outside it falls back to the default.
_LIMITS = {"vjoy_device": (1, 16), "forza_port": (1, 65535),
           "max_width": (160, 32768), "speed_limit_offset_kmh": (-20.0, 30.0)}

# String fields restricted to a fixed set; anything else falls back to
# the default.
_CHOICES = {"driving_style": ("relaxed", "standard", "assertive"),
            "speed_mode": ("manual", "cruise", "limit")}


@dataclass
class Settings:
    # A game profile id, or "auto" for the first profile whose process
    # is running. An id with no profile falls back to "auto".
    game: str = "auto"
    # Output device kind. "gamepad" = ViGEm Xbox 360. "wheel" = vJoy.
    device: str = "gamepad"
    # Let LiveParams fit while disengaged in games whose profile does
    # not set `passive_fit_safe` (off by default: in ETS2 the gamepad
    # rack assist makes wheel/keyboard-sourced samples bias the fit).
    passive_fit: bool = False
    # Disable active steering probing during onboarding calibration.
    # Default ON because probes dramatically accelerate LP convergence;
    # only turn it OFF if the small steering wobble during setup is
    # unwanted.
    no_probe: bool = False
    # Bypass the engagement gate (camera-calibrated + telemetry + FPS).
    # DEV ONLY — without calibration the truck won't track lanes.
    force_engage: bool = False
    # Forza Data Out UDP port — must match the in-game setting.
    forza_port: int = 7777
    # vJoy device index when device=wheel.
    vjoy_device: int = 1
    # cv2 overlay max width (px). Larger = nicer view, more GPU/CPU.
    max_width: int = 1600
    # Suppress the tuner window entirely (advanced; you lose the
    # Setup tab too, so leave this off unless you're scripting).
    no_tuner: bool = False
    # Run loop with no virtual-pad output (overlay-only mode for
    # capturing screenshots / debugging the model without driving).
    no_gamepad: bool = False
    # HUD mode: "user" (clean panels) or "dev" (stack-of-text dump).
    # Toggle live with the H hotkey; this value is the persisted default.
    hud_mode: str = "user"
    # List of simsteer.app.hotkeys ids that are disabled. Managed via
    # the Hotkeys tab. Stored as a list for JSON friendliness; lookup
    # treats it as a set.
    disabled_hotkeys: list[str] = None  # type: ignore[assignment]
    # Driving style: "relaxed", "standard" or "assertive". Shapes how
    # firmly the car follows the lane. Default "standard" keeps the
    # current behaviour.
    driving_style: str = "standard"
    # How the target speed is chosen: "manual" (the driver controls
    # speed, as today), "cruise" (hold a set speed) or "limit" (follow
    # the posted limit). Default "manual" so nothing changes until the
    # user opts in.
    speed_mode: str = "manual"
    # Km/h added to the posted limit when speed_mode is "limit"
    # (-20 to +30; negative drives under the limit). Default 0.0 =
    # exactly the limit.
    speed_limit_offset_kmh: float = 0.0
    # Play alert sounds for the new alerts. Default ON because an
    # alert nobody hears is no alert; only the new alert paths use it,
    # existing sounds are unaffected.
    alerts_sound: bool = True
    # Spoken co-driver callouts for alerts. Default OFF: voice is
    # intrusive, so it is opt-in.
    alerts_codriver: bool = False
    # Adjust driving for the load being hauled. Default OFF so the
    # tuned behaviour stays as is until enabled.
    load_aware: bool = False
    # Coach overtakes (when it is clear to pass). Default OFF; opt-in
    # since it adds prompts to the driving view.
    overtake_coach: bool = False
    # Keep a short clip around notable moments. Default OFF because it
    # writes video to disk.
    moment_clip: bool = False
    # Write a summary report at the end of a trip. Default OFF because
    # it writes a file after every session.
    trip_report: bool = False
    # Follow the route set in the game (ETS2): lane changes toward exits
    # and the next maneuver on the HUD. Default ON; it only acts while a
    # route is set and SimSteer is engaged.
    navigate: bool = True
    # Cap the speed for the bends of the route ahead. Default OFF: not
    # yet driven through SimSteer's own pedals in the game.
    navigate_speed: bool = False
    # Steer junction turns along the route. Default OFF: in the one turn
    # driven so far the truck ran wide (see docs/NAVIGATE.md).
    navigate_turns: bool = False

    def __post_init__(self) -> None:
        # Dataclass defaults for mutable types (list/dict) can't be
        # literal — share-state hazard. Resolve to a fresh empty list.
        if self.disabled_hotkeys is None:
            self.disabled_hotkeys = []
        # Runtime overrides are deliberately outside the persisted dataclass.
        self._runtime_overrides: dict = {}

    def override(self, **values) -> None:
        """Apply values for this run, retaining their persisted baseline."""
        for name, value in values.items():
            self._runtime_overrides.setdefault(name, getattr(self, name))
            setattr(self, name, value)

    def set_persistent(self, **values) -> None:
        """An explicit user edit replaces any runtime override of that field."""
        for name, value in values.items():
            self._runtime_overrides.pop(name, None)
            setattr(self, name, value)

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        """Read settings from disk. Missing file -> defaults, no
        warning. Unknown fields ignored (forward compat). Bad fields
        fall back to defaults (don't crash launch on a corrupted file).
        """
        p = path if path is not None else data_dir() / _SETTINGS_FILE
        if not snapshot_exists(p):
            return cls()
        try:
            raw = read_json_object(p)
        except (OSError, ValueError):
            state_warning(p, "unreadable; using defaults")
            return cls()
        if "passive_fit_ets2" in raw:
            raw.setdefault("passive_fit", raw.pop("passive_fit_ets2"))
        # Resolve postponed annotations before validating known fields.
        valid = {f.name for f in fields(cls)}
        hints = get_type_hints(cls)
        kwargs: dict = {}
        for k, v in raw.items():
            if k not in valid:
                continue
            try:
                value = _loaded_value(v, hints[k])
                if k in _LIMITS and not _LIMITS[k][0] <= value <= _LIMITS[k][1]:
                    raise ValueError("setting out of range")
                if k in _CHOICES and value not in _CHOICES[k]:
                    raise ValueError("unknown setting choice")
                kwargs[k] = value
            except (TypeError, ValueError, OverflowError):
                print(f"warning: invalid setting {k!r}; using default")
                state_warning(p, "has invalid values; using defaults")
        return cls(**kwargs)

    def save(self) -> None:
        """Save a complete snapshot, preserving the last one on failure."""
        saved = asdict(self)
        saved.update(self._runtime_overrides)
        atomic_save_json(data_dir() / _SETTINGS_FILE, saved)

    def path(self) -> str:
        """Filesystem path for display in the UI."""
        return str(data_dir() / _SETTINGS_FILE)
