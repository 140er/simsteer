# Game profiles

A game is one TOML file. SimSteer reads the built-in profiles from
`simsteer/games/profiles/` and yours from `%LOCALAPPDATA%\SimSteer\games\`
(or `$SIMSTEER_DATA_DIR/games/`). A profile of yours with the same `id` as a
built-in one replaces it.

```
python -m simsteer --list-games
```

prints every profile. A file with a mistake is skipped, and the error names
the file and the key, for example
`games\mygame.toml: liveparams.gamepad.sed: unknown key`. The other
profiles still load.

## Add a game

1. Copy a built-in profile whose telemetry your game shares, or start from
   the minimal one below, into `%LOCALAPPDATA%\SimSteer\games\<id>.toml`.
2. Set `id`, `display_name` and `process_names`.
3. Run `SimSteer-debug.exe --list-games` and check your game is listed.
4. Start the game, then SimSteer with `--game <id>` or `--game auto`.

A game with a telemetry format SimSteer cannot read yet needs a new adapter
in `simsteer/runtime/telemetry/`, added to `KINDS` there. Everything else is
data.

## Minimal profile

```toml
id = "mygame"
display_name = "My Game"
process_names = ["MyGame.exe"]

[telemetry]
kind = "scs_shm"
```

## Full example

```toml
id = "ets2"
display_name = "Euro Truck Simulator 2"
process_names = ["eurotrucks2.exe"]
steam_app_id = 227300
tested = true

[telemetry]
kind = "scs_shm"

[controller]
wheelbase_m = 4.0
steer_authority = 1.0
lookahead_s = 0.3
curvature_anticipation_s = 0.0

[camera]
fov_h_deg = 90.0
hint = "Interior cab view"

[capabilities]
longitudinal = true
speed_source = "telemetry"
synth_wheel_angle = false
passive_fit_safe = false

[liveparams.gates]
profile = "strict"

[liveparams.gamepad]
seed = [1.43, 0.0, 0.0]
lag_frames = 0

[liveparams.wheel]
seed = [1.41, 0.0, 0.0]
lag_frames = 1

[[setup]]
check = "scs_plugin"

[[setup]]
check = "camera_fov"
where = "Options > Gameplay > Camera"
```

## Keys

Only `id`, `display_name` and `telemetry.kind` are required. Every key not
listed here is an error.

### Top level

| Key | Type | Default | Meaning |
|---|---|---|---|
| `id` | string | required | Lowercase letters, digits, `-` and `_`. Names the state files (`calibration_<id>.json`). Not `auto` or `default`. |
| `display_name` | string | required | Shown in the tuner, the window title and `--list-games`. |
| `process_names` | list of strings | `[]` | Executable names. `--game auto` drives the first profile with one of them running. Case does not matter. |
| `tested` | bool | `false` | Someone has driven this game with SimSteer. `auto` falls back to the first tested profile when no known game runs. |
| `steam_app_id` | integer | none | The Steam app id, for finding the install folder. Not read yet. |

### `[telemetry]`

| Key | Type | Meaning |
|---|---|---|
| `kind` | string | The adapter: `scs_shm` (ETS2 and ATS shared memory through the scs-telemetry plugin) or `none` (no telemetry). |

Other keys in this table go to the adapter, and only the ones it declares
are allowed.

### `[controller]`

Starting values for the controller config, used until SimSteer has saved
`controller_<id>.json` for the game. Each is optional and falls back to the
built-in default.

| Key | Meaning |
|---|---|
| `wheelbase_m` | Front to rear axle, metres. Turns curvature into wheel angle. |
| `steer_authority` | Multiplier on the planned curvature. |
| `steer_max` | Cap on the steering axis. |
| `lookahead_s` | Steering actuator delay, seconds. |
| `curvature_anticipation_s` | Extra plan lookahead, seconds. |

### `[camera]`

| Key | Type | Meaning |
|---|---|---|
| `fov_h_deg` | number | Horizontal FOV seed, 10 to 170, used until `calibration_<id>.json` exists. |
| `hint` | string | The camera view to drive in. Not read yet. |
| `[camera.fov_source]` | table | Where the game saves its FOV: `file`, `key` and `axis` (`horizontal` or `vertical`). The calibration's FOV step reads it and skips measuring; a missing file or key falls back to measuring. `file` may use `~` and environment variables. Reads SCS `uset key "value"` lines and plain `key = value` lines. |

### `[capabilities]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `passive_fit_safe` | bool | `false` | LiveParams may learn while disengaged. Otherwise only with `--passive-fit`. |
| `longitudinal` | bool | `true` | SimSteer drives throttle and brake. Not read yet. |
| `speed_source` | string | `telemetry` | `telemetry` or `model`. Not read yet. |
| `synth_wheel_angle` | bool | `false` | The adapter derives wheel angle from yaw rate. Check labels this dependent evidence and cannot certify an independent steering fit from it. |

### `[liveparams]`

| Key | Meaning |
|---|---|
| `[liveparams.gates] profile` | `strict` (games that report the wheel angle) or `loose` (games where it is derived from yaw rate). |
| `[liveparams.gamepad] seed`, `[liveparams.wheel] seed` | `[a, b, c]` in `axis = a*wheel + b*wheel*v^2 + c`, the starting steering fit for that device until `liveparams_<id>_<device>.json` exists. Without one, `[10, 0, 0]`. |
| `[liveparams.gamepad] lag_frames`, `[liveparams.wheel] lag_frames` | integer 0 to 20: frames between the game's observed steering input and the wheel angle, used to pair samples for that device's steering fit. Without one, the gate profile's value (5 for `strict`, 1 for `loose`). ETS2's vJoy wheel uses 1 and its gamepad 0: with wheel-style absolute steering neither is smoothed. The Steering fit keeps the seed's speed term `b`, so a wrong `b` stays in the fit: after a fit at one speed the truck over- or under-steers at another. |

A trusted fit needs at least 100 accepted samples, including 10 samples
per turn with wheel magnitude at least 0.003 rad and a measured speed span
of at least 3 m/s across those excited samples. Each 3 m/s speed bin must
contain at least 10 excited samples before its measured speed range can
contribute to that span; one outlier cannot establish it. Older saved bins
without per-bin ranges use conservative inner bin edges. At one speed,
`wheel` and `wheel*v^2` are collinear, so sample count cannot identify the
two steering coefficients independently.
Steering progress includes coverage; the HUD names the missing turn or speed
variation. Older mature fits without coverage can attempt Check, and keep
normal engagement only if Check passes. A failed Check resets them for
Steering. A passed Check does not invent training coverage.

### Check evidence

Telemetry profiles require lane spread, absolute lane bias, lane excursions,
speed ratio, steering saturation and an independent held-out steering fit.
Profiles with `telemetry.kind = "none"` declare only the lane measurements
and saturation; this smaller contract cannot certify speed or steering fit.
The runtime still needs engaged driving with valid speed observations. Model
speed alone cannot establish that independent motion evidence.
Vision-only and yaw-derived profiles cannot reach Done under the current
independent-motion and steering-fit requirements.

Check freezes the fit before collecting validation observations and resumes
that snapshot after a restart. Training innovations do not count. Lane
changes are excluded; offsets beyond 1.8 m count as excursions. Opposite-sign
offset changes over 2 m within five frames indicate ego-lane reassignment,
bridging brief missing observations and smoothed transitions. Commanded lane
changes clear that window; an uncommanded crossing
fails the lane measurement. Required
measurements need their minimum sample count and at least 80% of their
offered observations. Check also needs 120 engaged seconds and at least
20 steering samples in each direction. Results are `PASS`, `FAIL`, or
`INSUFFICIENT_EVIDENCE`, with counts and denominators in the log.
A measured failure takes precedence over missing evidence, including steering
saturation when it prevents fit observations. Insufficient results have no
score. Per-frame logs carry compact counts; full evidence is written when
the outcome changes and at most once per second otherwise.

Saved certification is bound to the camera geometry, output device and id,
controller settings, profile capabilities, model hashes, adapter identity
and certification schema. Model startup hashes the loaded files. Semantic
changes to model inputs, decoding, tensor shapes or constants must increment
`ADAPTER_VERSION` in `core/model_identity.py`, in source and packaged builds.
Comments and formatting do not change that version or invalidate a Check. A
detected output binding reversal revokes direction verification. Changed
context requires an explicit Check again; missing evidence does not spend
a failed-fit attempt. In perspective mode, camera-learning changes within
0.5 degrees pitch/yaw and 5 cm height of the certified pose are tolerated;
larger cumulative changes require Check again. FOV, crop, warp and control
settings still invalidate immediately. This includes the k/l turn-in keys.
A changed output device id requires a new stopped direction verification.
An old state without a saved device id does not imply a device change.
Earlier saved passes become `INSUFFICIENT_EVIDENCE`, with the previous result
preserved as `legacy_result`. Camera and direction progress remain available.
`FAILED` blocks engagement and neutralizes AI output until calibration restarts.

### `[[setup]]`

One table per setup check: `check` names it, any other keys are its
settings (strings, numbers or booleans). Not read yet.
