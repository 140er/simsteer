# SimSteer device plugin (prototype)

Keeps the cab view on screen while SimSteer drives on the windscreen
device's camera. Off by default: SimSteer uses it only when started with
`--device-camera-hook` (`simsteer/runtime/device_frames.py`). The
bumper-camera route (`simsteer/games/ets2_device.py`) stays the default.

**It costs frame rate.** The game renders one extra frame for every three
it shows (80 a second to show 60). A PC without that headroom shows
fewer frames instead.

## Two ways, one kept

**Mode 3, the device view in every frame** (`--device-camera-view`): the
game draws the device's view itself, as a second view in its custom
multi-monitor mode (`simsteer.games.ets2_device.write_views`). The plugin
copies that part out of every third frame and tells the swap chain to show
only the cab part (`IDXGISwapChain2::SetSourceSize`). Nothing is hidden and
no camera is switched. A frame is taken every three 1/60 s steps of the
game's own clock (from the telemetry API), so the frames SimSteer drives on
stay 50 ms of game time apart when the game drops or doubles a frame:
98.1% of them on the test VM, against 97.9% for a screen capture.
The read-back never waits for the GPU (three staging textures), and the
plugin's own work is 0.2 ms at the 99th percentile. The sound is unchanged.

The cost is the game's: with the second view its own work per frame, from
one `Present` returning to the next being called, went from 8.6 to 12.9 ms
at motorway speed on the test VM, and 12.9% of frames took longer than one
refresh (1.3% without). Rendering at half scale, switching the mirrors off
or raising the game's priority changed nothing, so it is processor work per
view, which a plugin cannot take away. `Local\\SimSteerDeviceTimes` logs it
per `Present`: this plugin's work, the time inside `Present`, the frame's
start, and DXGI's count of refreshes and presents.

**Mode 2, interleaving** (`--device-camera-hook`): one frame in four is
drawn with the device camera and hidden. It upsets the game's fixed
1/60 s stepping and is kept only as the record of that experiment. The
rest of this file describes it.

## How interleaving works

It is an ordinary SCS SDK plugin: the game loads it from
`bin/win_x64/plugins`, the same way as the telemetry plugin. No injector.

1. It registers a *semantical* input device with the SDK's input API and
   presses `cam1` (cab) or `cam6` (device) through it. A stock
   `controls.sii` already listens to `semantical.cam1` and `semantical.cam6`,
   so nothing in the profile changes.
2. It patches `IDXGISwapChain::Present`. One frame in every `period` is
   built with the device camera; that frame is copied to shared memory
   (`Local\SimSteerDeviceFrame`) and not shown. All other frames are cab
   frames and are shown as usual.
3. `Local\SimSteerDeviceCtl` is the control block: `mode` 0 off, 1 hold
   the device camera (the screen shows it), 2 interleave.

A camera request made at the end of one frame is visible two presents
later (`phase = 2`); the SDK calls the input callback twice per shown
frame, so the schedule is driven from `Present`, not from the callback.

## Measured on the test VM (ETS2 1.62.4.2, RTX 4060, 1280x720, parked)

| | frames shown /s | device frames /s |
|---|---:|---:|
| plugin off | 60 (vsync) | - |
| interleave, period 3 | 59 | 30 |

Two minutes parked without a fault. Screenshots of the screen show the
cab every time while the exported frame shows the device view.

## Not known yet

- How it looks and sounds while driving: temporal effects and the audio
  listener may notice the camera changing for single frames.
- The frame copy blocks the game for 2 to 12 ms; it should read back a
  frame late instead.
- Driving quality on the exported frames, and frame rate while driving.
- Only `Present` is patched, not `Present1`.

## Risks

- No anti-cheat in ETS2 single player or Convoy. TruckersMP restricts
  plugins and will likely refuse this one.
- A game update can change the two-present delay; the plugin should
  measure it instead of assuming it.
- Other overlays also patch `Present` (Steam, RTSS). The hook chains to
  whatever was there, but the order is not tested.

## Build

MSVC: `cl /O2 /MT /EHs-c- /GR- /I <scs_sdk>/include /LD simsteer_device.cpp
/link /DEF:simsteer_device.def d3d11.lib dxgi.lib user32.lib`

`devctl.py set <mode> <period> <phase> <show_all>`, `stats`, `fps <s>`,
`grab <png>` (run in the game's desktop session).

## The game's clock around the hidden frame (measured 18 Dec 2026)

The plugin also registers with the telemetry API for the game's simulation
and render time at each frame start. Every device frame carries them in its
header, and `Local\\SimSteerDeviceTimes` keeps one row per `Present`
(`times.py` in the test rig dumps it).

The game's world moves in steps of 1/60 s. Without the hook every shown
frame is one step on (97.9%), and a 20 Hz screen capture sees frames three
steps apart (95.3%). With the hook, four frames go into three refreshes and
the steps fall on them unevenly: device frames are three steps apart only
84.6% of the time (two steps 12.2%), 15.9% of shown frames repeat the
frame before and 12.7% jump two steps, and the game's clock runs at 0.967
of real time. Turning the game's own vsync off, or holding the shown
frames one refresh apart from inside `Present`, did not change that.
This is why the hook drives worse than the plain bumper camera, and it is
not solved.
