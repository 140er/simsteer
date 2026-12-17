"""Runtime wiring of the driving-style presets to a live controller config.

`Personality` knows the presets; this module decides what the app does with
them: which style the player picked (persisted in the settings file), when it
is written into the live `ControllerConfig`, and what may be saved to disk.

While a preset is active the live config holds preset values for the six
longitudinal fields the presets own. Those values must never reach the
player's saved config, so every save of the controller config goes through
`DrivingStyle.save()`. It writes the player's own value for each of those
fields: the recorded baseline, or the live value when the player has moved
that slider since the preset was applied (the style then reads "Custom").

Picking a preset while Custom folds those slider edits into the baseline
first, so nothing the player typed is lost and the new preset is relative to
their tuning.
"""

from __future__ import annotations

import copy
import math
import threading

from simsteer.app.personality import WHITELIST, Personality
from simsteer.app.settings import Settings
from simsteer.core.control import ControllerConfig

_TOL = 1e-6


def style_setting(name: str) -> str:
    """Settings-file spelling of a preset name ("Relaxed" -> "relaxed")."""
    return name.lower()


def _preset_from_setting(value: str, names: tuple[str, ...]) -> str | None:
    for name in names:
        if style_setting(name) == value:
            return name
    return None


class DrivingStyle:
    """The selected driving style, bound to one live config and the settings."""

    def __init__(self, cfg: ControllerConfig, settings: Settings,
                 personality: Personality | None = None) -> None:
        self.cfg = cfg
        self.settings = settings
        self.personality = personality or Personality()
        name = _preset_from_setting(settings.driving_style, self.personality.names)
        if name is not None:
            self.personality.select(name)
        self._lock = threading.RLock()

    # ----- session start -----

    def start(self) -> None:
        """Record the config as the baseline, then apply the chosen preset.

        Call once, right after the config is loaded from disk and before any
        controller reads it. Standard changes nothing.
        """
        with self._lock:
            self.personality.snapshot(self.cfg)
            self.personality.apply(self.cfg)

    # ----- reading -----

    @property
    def names(self) -> tuple[str, ...]:
        return self.personality.names

    def current(self) -> str:
        """Selected preset, or "Custom" once a whitelisted value was moved."""
        with self._lock:
            return self.personality.current(self.cfg)

    # ----- changing -----

    def select(self, name: str) -> str:
        """Apply a preset by name and remember the choice. Raises on unknown names."""
        with self._lock:
            self._fold()
            self.personality.select(name)
            return self._applied()

    def cycle(self) -> str:
        """Next preset (Relaxed -> Standard -> Assertive -> Relaxed), applied."""
        with self._lock:
            self._fold()
            self.personality.cycle()
            return self._applied()

    def _applied(self) -> str:
        self.personality.apply(self.cfg)
        self._remember()
        return self.personality.current(self.cfg)

    def _remember(self) -> None:
        self.settings.set_persistent(
            driving_style=style_setting(self.personality.selected))
        try:
            self.settings.save()
        except OSError as exc:
            print(f"driving style: could not save the setting ({exc})")

    # ----- saving -----

    def persistable(self) -> ControllerConfig:
        """A copy of the live config holding the player's own values.

        The six preset-owned fields carry the baseline where the live value is
        still what the preset wrote, and the live value where the player has
        changed it. Every other field is the live value.
        """
        with self._lock:
            out = copy.copy(self.cfg)
            for field, value in self._player_values().items():
                setattr(out, field, value)
            return out

    def save(self, game: str | None = None) -> None:
        """Save the controller config without the preset's values."""
        self.persistable().save(game=game)

    def _player_values(self) -> dict[str, float]:
        preset = self.personality.values(self.personality.selected)
        base = self.personality.baseline
        values = {}
        for field in WHITELIST:
            live = float(getattr(self.cfg, field))
            untouched = math.isclose(live, preset[field], rel_tol=_TOL, abs_tol=_TOL)
            values[field] = base[field] if untouched else live
        return values

    def _fold(self) -> None:
        """Make the player's slider edits the new baseline before a preset change."""
        self.personality.snapshot(self.persistable())
