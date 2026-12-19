# SimSteer — Setup from source

This is the complete walkthrough for getting SimSteer running on a fresh
Windows machine, starting from the zipped source folder. If you were
handed a pre-built `SimSteer.exe` instead, skip to
[Drivers](#3-install-the-output-driver) and
[Per-game setup](#5-per-game-setup) — the rest is for building/running
from source.

If Smart App Control blocks `SimSteer.exe`, use
[Run from source](#run-from-source-smart-app-control): one script does
steps 1, 2 and 7.

> **What this is**: a bridge that screen-captures a driving game, runs
> comma.ai's openpilot vision+planning model on the frame, and steers
> the car through a virtual gamepad (ViGEm) or virtual wheel (vJoy).
> Supports Euro Truck Simulator 2, Forza Horizon 5, and Assetto Corsa.

---

## 0. What you need

| Requirement | Notes |
|---|---|
| **Windows 10/11** | The whole input + capture stack is Windows-only (ViGEm, vJoy, DXGI capture). |
| **Python 3.11** | Hard requirement — wheels for `onnxruntime-directml`, `vgamepad` etc. target 3.11. `py -3.11 --version` to check. |
| **A GPU that supports DirectML** | AMD / NVIDIA / Intel all work via DirectML. Without it vision falls back to CPU at ~4–8 FPS (too slow to engage). The original rig is an AMD 7900 XTX. |
| **~2 GB free disk** | venv + ONNX models + build output. |
| **One of the supported games** | ETS2, Forza Horizon 5, or Assetto Corsa. |

---

## 1. Unpack + create the virtual environment

```powershell
# from wherever you extracted the zip, e.g. C:\SimSteer\
cd "C:\SimSteer"

py -3.11 -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pulls:

| Package | Why |
|---|---|
| `numpy>=1.26,<2.0` | tensor math / decoding |
| `opencv-python>=4.9` | image warp, overlay drawing |
| `onnxruntime-directml>=1.17` | GPU inference (vision model) |
| `dxcam>=0.0.5` | fast DXGI screen capture |
| `mss>=9.0` | fallback screen capture |
| `vgamepad>=0.1.0` | ViGEm virtual Xbox 360 pad (gamepad output) |
| `customtkinter>=5.2,<6.0` | the tuner window |
| `pillow>=10.1` | HUD text rendering |

**Wheel mode:** `pyvjoy`, used by the vJoy wheel device (`--device wheel`),
installs with the other packages on Windows. SimSteer points it at the vJoy
driver's own `vJoyInterface.dll` (`C:\Program Files\vJoy\x64\`), because the
copy bundled with pyvjoy can predate the driver: the device then opens but
the game never sees it move. Set `SIMSTEER_VJOY_DLL` to use another path.

> **Path-with-spaces note**: this project is often developed in a path with a space, e.g.
> `C:\Sim Tools\SimSteer\`. Always quote the venv activate
> path, or activate once and run commands from the activated shell.

---

## 2. Fetch the model

The ONNX models aren't committed (they're ~59 MB and come from comma.ai's
repo). Fetch them once:

```powershell
python tools\fetch_model.py
```

This downloads `driving_vision.onnx` (~47 MB) and `driving_policy.onnx`
(~14 MB) over HTTPS from one pinned openpilot commit, checks their SHA256
in a cache (`~\.cache\simsteer\models`), then copies them into
`models\`. A cached file with the wrong hash is refused and downloaded
again. Add `--check` to also check the models' inputs and outputs against
`simsteer\core\constants.py`. Verify:

```powershell
Get-ChildItem models\*.onnx
```

You should see both files. The app does a fatal preflight check if
they're missing or truncated.

---

## 3. Install the output driver

SimSteer drives the game through a **virtual** controller. Pick based on
how you want to steer:

### Gamepad (default — `--device gamepad`)
**ViGEm Bus Driver** — emulates an Xbox 360 pad.
- Download: https://github.com/nefarius/ViGEmBus/releases
- Run the `.msi`, **reboot**.

### Wheel (`--device wheel`)
**vJoy** — emulates a DirectInput wheel. ETS2 treats it as a real wheel
and skips its speed-sensitive gamepad rack assist, giving a linear
axis→wheel response (often nicer to tune).
- Download: https://github.com/njz3/vJoy/releases
- Run the installer, **reboot**.
- `pyvjoy` comes with the packages from step 1.

> You only need the one matching your `--device`. Gamepad is the default
> and the simplest to get going.

### Shortcut: the driver scripts

Instead of installing by hand, run the helper (installs **both** ViGEm
and vJoy + `pyvjoy` into the venv; self-elevates, one UAC prompt):

```powershell
.\tools\install_drivers.ps1
```

To remove them again — useful when a real wheel (e.g. a Fanatec) fights
the always-present virtual devices:

```powershell
.\tools\uninstall_drivers.ps1
```

Both want a reboot afterward so the kernel drivers load / unload cleanly.

---

### Force feedback pass-through

With `--device wheel`, the game sends its force feedback to the vJoy wheel
SimSteer steers with. `--ffb-cap PERCENT` passes it on to your real force
feedback wheel:

- Force reaches the wheel **only while SimSteer is engaged** and has no
  fault. Disengaging (INSERT, brake takeover), any fault or quitting
  releases the wheel at once: every effect stops and is unloaded.
- The wheel's device gain is capped at PERCENT of its peak torque before
  any effect plays (2 percent of a 25 Nm base is about 0.5 Nm). Values
  outside 1 to 15 are refused. If the wheel refuses the cap, nothing plays.
- Your wheel does not steer the game in this mode; it only feels the
  game's forces. Hold it lightly: start low and raise the cap in small
  steps.
- vJoy device force feedback must be enabled in *Configure vJoy*. The
  console prints `FFB pass-through ready` at start, or why it is off.

## 4. (ETS2 only) Install the SCS telemetry plugin

SimSteer reads speed + wheel angle from ETS2 via an SCS telemetry plugin.

- If a built `prereqs\scs-telemetry.dll` is present, the app offers a
  one-click install on first launch (it copies the DLL into
  `<ETS2>\bin\win_x64\plugins\`). Accept the UAC prompt.
- If that DLL isn't in your copy, grab a release from
  https://github.com/RenCloud/scs-sdk-plugin/releases and drop the
  64-bit `scs-telemetry.dll` into `<ETS2>\bin\win_x64\plugins\` yourself.

Forza and AC need no plugin (see per-game setup below).

---

## 5. Per-game setup

Only do the game(s) you'll actually drive.

### Euro Truck Simulator 2
- **Use Wheel (absolute) steering and set steering deadzone to 0%.**
  ETS2 defaults to ~16%, which eats the
  AI's small steering inputs and makes driving look broken.
  *Options → Controls → Steering deadzone → 0%.* The app warns on startup
  if it detects a non-zero value.
- **Camera**: interior cab (F1).
- For the optional bumper-camera mod, copy `comma_wide_cam.scs` into `Documents\Euro Truck Simulator 2\mod\` and enable **Comma Wide Cam** in your profile's Mod Manager.
- **Window mode**: windowed or borderless — **not** exclusive fullscreen
  (screen capture needs a composited window).
- **Controller binding**: with SimSteer running, ETS2 sees the virtual
  pad/wheel as a new device. Bind the steering axis to it. Use the
  wiggle keys (`1`–`0`) on the overlay window while disengaged to make
  one input move so ETS2's binding wizard can detect it.

### Forza Horizon 5
- *Settings → HUD and Gameplay → Data Out → **ON***
- Data Out IP Address: `127.0.0.1`
- Data Out IP Port: `7777`
- Data Out Packet Format: **Dash**
- Camera: bumper or cockpit. Window: windowed/borderless.

### Assetto Corsa
- Launch through **Content Manager** (https://acstuff.ru/app/) — more
  reliable shared-memory telemetry than the stock launcher.
- Camera: cockpit/interior. Window: windowed/borderless.

---

## 6. Camera FOV

SimSteer needs your game's **horizontal FOV** to warp the capture into
the model's virtual cameras. Calibration reads it from the game's config
when the profile provides a source; otherwise it measures once and asks
you to accept the result. You can enter a known value instead:

1. Find your in-game FOV setting:
   - **ETS2**: Options → Gameplay → Camera → *Field of view*.
   - **AC**: Options → Video → *Camera FOV*.
   - **Forza**: Settings → Difficulty → *Camera FOV*.
2. In the SimSteer tuner, open **Camera & Calibration** and set
   **Capture VFOV** so it matches. (The tuner takes a *vertical* FOV and
   derives horizontal from your capture aspect ratio.)
3. Verify while driving: the HUD's **FOV** line shows
   `ratio vx_model/v_ego`. Drive a straight road at highway speed:
   - `~1.00` (±5%) → FOV is right.
   - `> 1.05` → FOV too low, widen it.
   - `< 0.95` → FOV too high, narrow it.

The Camera step learns pitch, yaw and camera height. FOV stays fixed
after the player accepts or enters it.

---

## 7. Run it

From the activated venv:

```powershell
python -m simsteer                 # saved settings (default: gamepad, auto-detect)
python -m simsteer --device wheel  # vJoy wheel output
python -m simsteer --game ets2     # force a specific game
python -m simsteer --no-gamepad    # overlay only, no virtual device (dry run)
```

See [all CLI flags](#cli-flags) below.

On launch you get an **overlay window** (the camera view with the model's
plan drawn on it) and a **tuner window** (collapsible sections of live
knobs). The console / launcher tells you what's missing if a preflight
check fails.

### First drive (calibration)
SimSteer walks you through four steps at the top of the overlay, as
in `CALIBRATE 2/4 Camera 63% ~3 min`. The target is under 10 minutes of
highway driving.
1. **FOV.** Drive straight above 30 km/h. SimSteer measures your FOV
   once and shows it. **INSERT** accepts it, **BACKSPACE** keeps
   yours. Setting FOV by hand during this step (tuner, `[` `]`) uses
   that value.
2. **Camera.** Drive manually on a highway with small steering
   inputs; big inputs pause it.
3. **Steering.** Press **INSERT** and let SimSteer drive. It asks for
   a straight stretch, gentle curves, two lane changes and a slow
   turn while it fits the steering.
4. **Check.** Two minutes of engaged highway driving. It ends with
   `CALIBRATED score 0.86`, or names the step to redo and why and
   goes back to it.

Progress saves as you go, so quitting resumes where you stopped.
**R** starts over at FOV.

**INSERT** toggles engage/disengage any time.

See [docs/TUNING.md](TUNING.md) for what every knob does and how to fix
bad driving, and [docs/ARCHITECTURE.md](ARCHITECTURE.md) for how the
pipeline works.

---

## 8. (Optional) Build a standalone .exe

To produce a no-Python-required bundle (for sharing with non-developers):

```powershell
& ".\.venv\Scripts\Activate.ps1"
pip install pyinstaller
python tools\fetch_model.py     # models must be present to bundle them
.\build.bat
```

Output: `dist\SimSteer\` containing `SimSteer.exe` (windowed) and
`SimSteer-debug.exe` (console). See [RELEASE.md](../RELEASE.md) for the
full release/zip checklist, including the optional code-signing step.

> **Close any running `SimSteer.exe` before rebuilding** — PyInstaller
> can't overwrite a locked exe and the build will fail on "Access is
> denied."

---

## Saved state and upgrades

Source and packaged runs save settings and calibration in
`%LOCALAPPDATA%\SimSteer` on Windows and `$XDG_DATA_HOME/SimSteer`
(or `~/.local/share/SimSteer`) elsewhere. Runtime snapshots use atomic
replacement. Driving sessions send saves to one background writer and
flush the final snapshots after output stops.

On the first live start, an empty data directory imports user-owned
settings, calibration, learned state and first-drive completion flags from
the old source/app directory. JSON state passes the normal guarded loaders.
Unusable calibration and learner files stay at the source so startup can
use the game profile's seeds. Settings retain valid fields when another
field is invalid. The import records completion,
keeps the original files and preserves existing per-user state. An
interrupted import resumes without overwriting completed files.

If an upgrade already removed the old root files, copy your saved files
into the data directory before starting SimSteer.

A temporary lack of vehicle identity holds engagement until telemetry
identifies the vehicle. The same vehicle restores the saved certificate;
a changed vehicle requires confirmation and a new Check. Readers without
vehicle identity support keep calibrations scoped to the remaining context.

## Run from source (Smart App Control)

Windows 11 can run Smart App Control, which blocks apps that are neither
signed nor known to Microsoft's cloud service. `SimSteer.exe` is
unsigned, so it can be blocked. Keep Smart App Control on and run
SimSteer from source. Older Windows configurations require a reset to
turn it back on after disabling it;
[recent updates allow re-enabling it without a reset](https://support.microsoft.com/en-us/windows/security/threat-malware-protection/smart-app-control-frequently-asked-questions).

```powershell
.\run-from-source.bat                  # or double-click it
.\run-from-source.bat --list-games     # arguments go to python -m simsteer
```

`run-from-source.bat` starts `run-from-source.ps1` with
`-ExecutionPolicy Bypass`, because Windows doesn't run `.ps1` files by
default. The script:

1. Looks for [uv](https://docs.astral.sh/uv/). If it's missing, it
   shows the official install command and asks before running it:
   `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Creates `.venv` with Python 3.11. uv downloads a private Python if
   none is installed; your system Python is left alone.
3. Runs `uv pip install -e .`, then again only when `pyproject.toml`
   changes.
4. Fetches the models with `tools\fetch_model.py` if `models\` lacks them.
5. Runs `python -m simsteer` with your arguments and returns its exit
   code.

A second run reuses `.venv` and the models, so it starts at once and
works offline. If `.venv` is broken or uses an older Python, the script
says so; delete `.venv` and run it again.

SimSteer runs as Python code using uv, Python and the packages' own
binary files. On a Windows 11 machine with Smart App Control in enforce
mode, this path passed `--help`, `--list-games` and a 60-frame headless
replay without a Code Integrity block. That does not guarantee every
future package version will be accepted. If Windows blocks something,
the script names the step that failed, and Event Viewer shows the blocked file
under *Applications and Services Logs → Microsoft → Windows →
CodeIntegrity → Operational*.

Drivers (step 3), per-game setup (step 5) and the FOV (step 6) are the
same as for the exe.

## CLI flags

| Flag | Default | What it does |
|---|---|---|
| `--game {auto,<profile id>}` | auto | Which game profile to drive. `auto` picks the first profile whose process is running, else the first tested one. A saved id with no profile falls back to `auto`. |
| `--list-games` | — | Print every game profile (built-in and yours from `%LOCALAPPDATA%\SimSteer\games\`) and exit. Broken profile files are named on stderr. |
| `--device {gamepad,wheel}` | gamepad | Output device. gamepad = ViGEm Xbox 360; wheel = vJoy. |
| `--vjoy-device N` | 1 | vJoy device index when `--device wheel`. |
| `--ffb-cap PERCENT` | off | With `--device wheel`: pass the game's force feedback to your real wheel while engaged, device gain capped at PERCENT (1 to 15). See [Force feedback pass-through](#force-feedback-pass-through). |
| `--max-width N` | 1600 | Cap overlay window width (px). |
| `--no-gamepad` | off | Run overlay + model but open no virtual device. Skips ViGEm/vJoy preflight. Dry-run. |
| `--no-tuner` | off | Don't open the tuner window. (You lose the Setup tab too.) |
| `--passive-fit` | off | Allow LiveParams to learn while disengaged in games whose profile does not set `passive_fit_safe`, such as ETS2 (risky — see TUNING.md). `--passive-fit-ets2` still works. |
| `--force-engage` | off | **Dev only.** Bypass the calibration / FPS / telemetry engage gate. |
| `--record DIR` | — | Record 960 px JPEG frames and telemetry to `DIR` while you drive. Stops after `--seconds` (default 900) or Ctrl+C. |
| `--source CLIP` | — | Replay a recorded clip folder (or video) through the loop instead of the screen. No device output; starts from the clip's saved state and never touches yours. |
| `--headless` | off | No window, no tuner, no keys. |
| `--max-frames N` | — | Stop after N frames. |
| `--log-jsonl PATH` | — | One JSON line per frame: `t`, `v_ego`, `steer_axis`, `curvature`, throttle, brake, engaged, telemetry state. Two replays of one clip write identical files. |
| `--log-timing` | off | Add per-stage `cap_ms`, `warp_ms`, `model_ms`, `ctrl_ms`, `frame_ms` to the log lines (these differ run to run). |

CLI flags override saved settings for that run only;
`%LOCALAPPDATA%\SimSteer\settings.json` holds the persistent defaults.

Replay a drive headless, for example to compare a change against a
recorded clip or to time the loop:

```powershell
python -m simsteer --record clips\drive1 --seconds 900
python -m simsteer --source clips\drive1 --headless --log-jsonl out.jsonl
python tools\make_synthetic_clip.py        # a clip without a game
python tools\replay_bench.py --trunk origin/main --head HEAD --runs 3
```

---

## Record a drive video

`scripts\record_drive_video.ps1` records the ETS2 window and the SimSteer HUD
side by side to one MP4 while SimSteer is engaged and driving a fixed
scenario. A pull request that changes how the truck drives attaches this clip
(see `REVIEW.md`).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\record_drive_video.ps1 -List
powershell -ExecutionPolicy Bypass -File scripts\record_drive_video.ps1 -Scenario lane_change -StateSeed <calibrated-data-dir> -OutDir <clips-dir>
```

Before you run it:

- ETS2 is running, windowed or borderless on the primary monitor, with the
  scenario's save loaded from the menu (**Load game**); the script does not
  load saves.
- The SimSteer overlay must not overlap the game: put it on a second monitor
  or give it a spot beside the game with `-HudRect x,y,w,h`.
- The clip shows the **device camera**: the fixed windscreen camera the SimSteer
  device mod puts in ETS2's bumper-camera slot (key 6), which is the picture
  SimSteer is calibrated on. The mod (`simsteer_device`) must be active in the
  ETS2 profile. The take selects the camera itself and stops if the picture does
  not show it; `-Camera cab` records the cab instead. The device-camera *hook*
  (`--device-camera-hook`, which keeps the cab on screen and costs frame rate)
  stays opt-in and off for takes, and the helper refuses it.
- `-StateSeed` is a calibrated SimSteer data folder, calibrated on the camera you
  record. A calibration made in the cab misreads the device camera (and the other
  way round), and the take fails its checks. The script copies it
  into a fresh temp folder (`-TempRoot`, default your temp folder) and sets
  `SIMSTEER_DATA_DIR` to that copy, so your own `%LOCALAPPDATA%\SimSteer` and
  the seed are never written. Without a seed SimSteer is uncalibrated and
  will not engage. Scenarios may override saved settings in that copy, for
  example `navigate = false` so the route does not add lane changes of its own.
- `ffmpeg` is on `PATH`, or pass `-Ffmpeg <path>`, or `pip install
  imageio-ffmpeg` into the Python that runs the script (`-Python` picks one;
  default `.venv` or `venv` in the repo, else `python`).
- The virtual gamepad driver is installed (step 3) and nothing else is
  running SimSteer.
- The checkout is clean and its head is pushed; the clip must show the
  commit the PR is at. `-AllowUnpushed` is for rehearsals only.

What a take does:

1. Starts SimSteer with `--device gamepad` only. It never opens a wheel,
   never passes `--ffb-cap` or `--force-engage`, and the helper refuses
   those if asked. Nothing is written into an ETS2 folder, and an `-OutDir`
   inside one is refused.
2. Selects the camera (key 6, or 1 for `-Camera cab`) and checks from the picture
   that it took: the cab shows a dark dash and a dark roof band, the device
   camera shows road and sky.
3. For a parked save (`preroll_kph` in the scenario), brings the game to the
   foreground, clears ETS2's pause menu (ETS2 pauses when it loses focus),
   and holds W with the gear selector in D until the truck is up to speed,
   releasing the parking brake if it does not move. This part is not filmed.
4. Starts recording, presses INSERT (again, up to three times, if SimSteer
   refused or dropped the engage, for example on a low-frame-rate dropout) and
   waits for the log to say engaged.
5. Presses the scenario's keys on a timeline measured from the moment of
   engagement. SimSteer's hotkeys are sent as virtual-key events with no scan
   code: SimSteer polls them, and ETS2, which reads scan codes, does not turn
   its camera on NumPad 4 and 6.
6. Presses INSERT again to disengage, stops SimSteer and deletes the temp
   folder, and checks the finished take.

A take passes only if all of these hold, each with its value in the `.json`:
the pictures look like the requested camera (at least 60%, and at most 10% like
the other); the truck's median engaged speed is at least 20 km/h and it never
drops under 40% of that (a crash or a stop); SimSteer stayed engaged for 90% of
the scenario with no output fault; the model's speed is within 15% of the
game's on at least 60% of frames (a wrong camera or calibration reads it badly);
lane lines are seen on at least 40% of frames with an offset RMS of 0.6 m or
less; and consecutive pictures differ (not a frozen or paused game).

The recorder runs below normal priority at 15 fps because SimSteer disengages
on a low frame rate; a slow machine can still drop out, and the clip then
ends early with that result in its log. Exit codes: 0 clean take, 3 never
engaged, 4 disengaged before the end, 5 the take failed its checks (the clip
is still written, with the failed checks in its `.json`), 2 setup problem. A failed take keeps SimSteer's console output next to the clip as
`failed-<scenario>-<sha8>-<time>.stdout.txt` (and `.err`).

Next to each clip, `<scenario>-<sha8>-<time>.mp4`, it writes `.json` with the
head sha, branch, scenario, start time, clip and engaged seconds, the keys it
pressed and when, the pre-roll, the window rectangles, the SimSteer arguments
and the result, and `.simsteer.jsonl`, the SimSteer log of that take. Put the
sha, scenario and length from the `.json` in the PR body.

**Clips stay private.** Drive clips show the game and contain the player's
screen. Keep them on a local path, link that path in the PR and hand the
file to the maintainer; do not upload them to a public PR, issue or release.
`*.mp4` is in `.gitignore`; do not force-add a clip.

| Scenario | Starts from | Keys (after engage) | Needs on the head |
|---|---|---|---|
| `lane_change` | `quicksave`, parked, rolled to 55 km/h | NumPad 4 at 8 s, NumPad 6 at 24 s | lane change |
| `overtake` | `sim_overtake` | none | overtake coach |
| `set_speed` | `sim_set_speed` | none | set speed from the game |
| `load_scaling` | `sim_load_scaling` | none | load-aware longitudinal scaling |
| `driving_style` | `quicksave`, parked, rolled to 55 km/h | Home at 8, 18 and 28 s | driving-style key |
| `roundabout` | `sim_roundabout` | none | roundabout handling |
| `exit` | `sim_exit` | Page Down at 5 s | exit handling |
| `junction` | `sim_junction` | Page Up at 5 s | junction handling |

The saves named `sim_*` are yours to create in game (one per scenario, on
the stretch of road the scenario names) and keep a copy of; only `lane_change`
has been recorded so far. The
scenarios, their keys and what each take should show are in
`tools\drive_scenarios.toml`; add one there to record a new situation.

The recorder grabs the screen with `mss`, so an exclusive-fullscreen game
records black: run ETS2 windowed or borderless.

---

## Where data lives

| | Location |
|---|---|
| Models, bundled DLLs | `models\`, `prereqs\` (read-only) |
| Per-user calibration / steering fits | `%LOCALAPPDATA%\SimSteer\` (read/write) |
| Audio cues | `assets\*.wav` (optional, read-only) |

To restart calibration for a game, delete its files in
`%LOCALAPPDATA%\SimSteer\` (`livecalib_state_<game>.json`,
`liveparams_<game>_<device>.json`, `calibflow_<game>_<device>.json`), or
just press `R` in the overlay.

## Troubleshooting

- **Truck doesn't steer (ETS2)** → deadzone isn't 0.
- **"Cannot engage — frame rate too low"** → DirectML didn't load, vision
  is on CPU. Reinstall `onnxruntime-directml`.
- **Plan veers way off the road / truck won't hold a lane** → FOV is
  wrong. See [step 6](#6-camera-fov).
- **"Game telemetry not detected"** → SCS plugin missing (ETS2), Data Out
  off (Forza), or AC not in a session.
- **Game launched as admin** → launch SimSteer as admin too (shared
  memory lives in per-session namespaces).
- **Build fails "Access is denied" on SimSteer.exe** → a copy is still
  running; close it first.
