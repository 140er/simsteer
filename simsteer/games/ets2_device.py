"""The SimSteer windscreen device for ETS2: a fixed camera of its own.

SimSteer drives on what the screen shows. With the interior camera that
depends on the seat, the head position and the truck's own FOV, and every
change asks for a new calibration. This builds a small mod that turns
the game's bumper-camera slot into a fixed forward camera at the
windscreen, and sets a profile up to use it:

    build_mod(path)            the `.scs` mod (a plain zip)
    enable_mod(profile_dir)    list it in the profile's active mods
    bind_camera(profile_dir)   let a button of SimSteer's pad select it

The game has one main view, so while SimSteer drives on the device the
screen shows the device's picture rather than the cab.

Profiles are rewritten as plain text; the game accepts that. The first
change to each file keeps the original next to it as `<name>.simsteer-backup`.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from simsteer.games.scs_sii import decode

MOD_NAME = "simsteer_device"
DISPLAY_NAME = "SimSteer Device"
MOD_VERSION = "1.0"
# The pad button that selects the device camera, as ETS2 names it.
CAMERA_BUTTON = "joy.b10"
BACKUP_SUFFIX = ".simsteer-backup"


@dataclass(frozen=True)
class DeviceCamera:
    """Where the device looks from. `offset` is metres from the game's
    bumper-camera mount: x right, y up, z back. `fov_deg` is the value
    of the game's `camera_fov`."""
    offset: tuple[float, float, float] = (0.0, 2.4, -0.1)
    fov_deg: float = 60.0


@dataclass(frozen=True)
class DeviceViewSetup:
    """The device's own view, drawn by the game next to the cab view in every
    frame (the game's custom multi-monitor mode). The frame is split: the
    cab view takes the left `cab_width` of it, with the game's UI, and the
    device view the top `device_height` of the strip to its right. The
    SimSteer device plugin shows only the cab part, stretched over the
    window, so the cab view is drawn squeezed with both its angles forced.

    `cab_fov_deg` and `cab_heading_deg` reproduce the cab camera's normal
    16:9 picture (matched by eye on a Volvo FH, default seat). `offset` moves
    the device view from the driver's head, in metres: x right, y up, z back;
    the values put it mid-windscreen in a left-hand-drive cab, and
    `pitch_deg` levels it, because the cab camera looks slightly down."""
    cab_width: float = 2 / 3
    cab_fov_deg: tuple[float, float] = (106.0, 73.4)
    cab_heading_deg: float = -6.5
    device_height: float = 0.5
    offset: tuple[float, float, float] = (0.7, -0.45, -1.5)
    pitch_deg: float = 6.7
    fov_deg: tuple[float, float] = (71.0, 43.8)


def _view(name: str, x: float, width: float, height: float, offset: tuple[float, float, float],
          heading: float, pitch: float, fov: tuple[float, float], interior: bool) -> str:
    return (f"monitor_config : .simsteer.{name} {{\n"
            f" name: {name}\n"
            f" normalized_x: {x:.6f}\n normalized_y: 0.000000\n"
            f" normalized_width: {width:.6f}\n normalized_height: {height:.6f}\n"
            " horizontal_fov_relative_offset: 0.000000\n vertical_fov_relative_offset: 0.000000\n"
            f" heading_offset: {heading:.6f}\n pitch_offset: {pitch:.6f}\n roll_offset: 0.000000\n"
            f" camera_space_offset: ({offset[0]:.6f}, {offset[1]:.6f}, {offset[2]:.6f})\n"
            f" horizontal_fov_override: {fov[0]:.6f}\n vertical_fov_override: {fov[1]:.6f}\n"
            " frustum_subrect_x: 0.000000\n frustum_subrect_y: 0.000000\n"
            " frustum_subrect_width: 1.000000\n frustum_subrect_height: 1.000000\n"
            f" render_interior: {'true' if interior else 'false'}\n render_exterior: true\n}}\n\n")


def views_config(setup: DeviceViewSetup = DeviceViewSetup()) -> str:
    """The text of `multimon_config.sii` for the cab view plus the device view."""
    return ("SiiNunit\n{\n"
            "multimon_config : .simsteer.multimon {\n"
            # The UI stays on the cab part, or its widgets land in the device's picture.
            f" normalized_ui_x: 0.000000\n normalized_ui_width: {setup.cab_width:.6f}\n"
            " monitors: 2\n monitors[0]: .simsteer.cab\n monitors[1]: .simsteer.device\n}\n\n"
            # The first view is the primary one.
            + _view("cab", 0.0, setup.cab_width, 1.0, (0.0, 0.0, 0.0), setup.cab_heading_deg, 0.0,
                    setup.cab_fov_deg, True)
            + _view("device", setup.cab_width, 1.0 - setup.cab_width, setup.device_height,
                    setup.offset, 0.0, setup.pitch_deg, setup.fov_deg, False)
            + "}\n")


def write_views(game_dir: Path, setup: DeviceViewSetup = DeviceViewSetup()) -> bool:
    """Set the game up to draw the device view: write `multimon_config.sii`
    into the game's documents folder and switch `config.cfg` to the custom
    multi-monitor mode. Run with the game closed. True when anything changed."""
    game_dir = Path(game_dir)
    changed = False
    target = game_dir / "multimon_config.sii"
    text = views_config(setup)
    if not target.exists() or target.read_text(encoding="utf-8") != text:
        if target.exists():
            backup = target.with_name(target.name + BACKUP_SUFFIX)
            if not backup.exists():
                backup.write_bytes(target.read_bytes())
        target.write_text(text, encoding="utf-8")
        changed = True
    config = game_dir / "config.cfg"
    old = config.read_text(encoding="utf-8")
    new, count = re.subn(r'^uset r_multimon_mode "[^"]*"', 'uset r_multimon_mode "4"', old, flags=re.MULTILINE)
    if count == 0:
        raise ValueError("config.cfg has no r_multimon_mode")
    if new != old:
        backup = config.with_name(config.name + BACKUP_SUFFIX)
        if not backup.exists():
            backup.write_text(old, encoding="utf-8")
        config.write_text(new, encoding="utf-8")
        changed = True
    return changed


def _manifest() -> str:
    return ("SiiNunit\n{\n"
            "mod_package : .package_name\n{\n"
            f'\tpackage_version: "{MOD_VERSION}"\n'
            f'\tdisplay_name: "{DISPLAY_NAME}"\n'
            '\tauthor: "SimSteer"\n'
            '\tcategory[]: "other"\n'
            '\tdescription_file: "description.txt"\n'
            "}\n}\n")


def _camera_unit(camera: DeviceCamera) -> str:
    x, y, z = camera.offset
    return ("vehicle_bumper_camera: camera.bumper.basic\n{\n"
            f"\tcamera_offset: ({x:g}, {y:g}, {z:g})\n"
            f"\tcamera_fov: {camera.fov_deg:g}\n"
            "}\n")


def build_mod(path: Path, camera: DeviceCamera = DeviceCamera()) -> Path:
    """Write the mod to `path`, a file or the game's `mod` folder."""
    path = Path(path)
    if path.is_dir():
        path = path / f"{MOD_NAME}.scs"
    files = {
        "manifest.sii": _manifest(),
        "description.txt": ("SimSteer's windscreen device: a fixed forward camera on the "
                            "bumper camera slot. SimSteer selects it when it drives.\n"),
        "def/camera/units/bumper_basic.sui": _camera_unit(camera),
    }
    # The game mounts stored (uncompressed) zips; fixed dates keep the file reproducible.
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, text in files.items():
            archive.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), text)
    return path


def _rewrite(path: Path, edit) -> bool:
    """Apply `edit(text) -> text` to an `.sii` file. True when it changed."""
    raw = path.read_bytes()
    text = decode(raw)
    new = edit(text)
    if new == text and raw[:4] != b"ScsC":
        return False
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if not backup.exists():
        backup.write_bytes(raw)
    path.write_bytes(new.encode("utf-8"))
    return new != text


def enable_mod(profile_dir: Path) -> bool:
    """List the mod as active in `profile.sii`. True when it was added."""
    entry = f"{MOD_NAME}|{DISPLAY_NAME}"

    def edit(text: str) -> str:
        if f'"{entry}"' in text:
            return text
        newline = "\r\n" if "\r\n" in text else "\n"
        count = re.search(r"^(\s*)active_mods:\s*(\d+)\s*$", text, flags=re.MULTILINE)
        if count is None:
            raise ValueError("profile.sii has no active_mods list")
        indent, n = count.group(1), int(count.group(2))
        lines = [f"{indent}active_mods: {n + 1}"]
        existing = re.findall(r"^\s*active_mods\[\d+\]:.*$", text, flags=re.MULTILINE)
        lines += [line.rstrip("\r") for line in existing]
        lines.append(f'{indent}active_mods[{n}]: "{entry}"')
        start = count.start()
        end = count.end()
        for match in re.finditer(r"^\s*active_mods\[\d+\]:.*$", text, flags=re.MULTILINE):
            end = max(end, match.end())
        return text[:start] + newline.join(lines) + text[end:]

    return _rewrite(Path(profile_dir) / "profile.sii", edit)


def bind_camera(profile_dir: Path, button: str = CAMERA_BUTTON) -> bool:
    """Let `button` select the bumper-camera slot. True when it was added."""
    def edit(text: str) -> str:
        match = re.search(r'"mix cam6 `([^`]*)`"', text)
        if match is None:
            raise ValueError("controls.sii has no cam6 binding")
        if f"{button}?0" in match.group(1):
            return text
        return (text[:match.start(1)] + match.group(1) + f" | {button}?0"
                + text[match.end(1):])

    return _rewrite(Path(profile_dir) / "controls.sii", edit)
