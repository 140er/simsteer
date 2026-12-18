# Navigate on openpilot for ETS2: design

Goal: SimSteer follows the route the player set in ETS2. It gets into the
right lane before an exit, takes exits and forks, slows down ahead of
maneuvers, and shows what it is doing on the HUD. No setup by the player.

## What openpilot does

comma's Navigate on openpilot had three parts:

| openpilot | job | SimSteer |
|---|---|---|
| `navd` (Mapbox route) → `navInstruction` | next maneuver: type, side, distance | `core/route.py` from the game's own route |
| `navModel` → nav features into the driving model | the model keeps left or right at forks and exits | not possible: the public driving policy has no nav input any more. Desire pulses and a route speed cap instead |
| UI: maneuver banner with distance, ETA | status | HUD line: next maneuver, side, distance, destination |

In openpilot the driver still started every lane change with the blinker.
SimSteer has no driver hand on a stalk, so it starts them itself.

## Route source

| source | per maneuver | setup | verdict |
|---|---|---|---|
| SCS Telemetry SDK | no, only distance and time to destination | none | display only |
| Route Advisor minimap from the screen | direction, no distance | Route Advisor must be visible, breaks with UI scale and skins | rejected |
| map files (.scs) + own routing | yes | extract gigabytes of game data, own router that may pick another road than the game | rejected |
| save game | waypoints only, only after a save | none | rejected |
| **the game's own route in memory** | **yes: every node of the route with position, direction and distance to the end, and the junction pieces it passes** | **none** | **chosen** |

The game keeps the active GPS route as a list of map nodes
(`gps_manager → route_task → physical_route_items`). Each node has a world
position, a direction and the road or junction piece on either side of it.
The layout was published under the MIT licence by the ts-extra-utilities and
ETS2LA plugin projects (credited in `ets2_route.py`).

SimSteer reads it from outside the game with `ReadProcessMemory`
(`simsteer/runtime/telemetry/ets2_route.py`). There is no extra plugin to
install, and a bad read cannot crash the game: it only fails in SimSteer.

The cost: the addresses are found by byte patterns that can change with a
game update. Every read is checked (sizes, readable pointers, distances that
fall along the route, total distance against the SDK's own navigation
distance). When a check fails the route is "unavailable", the HUD says so and
the manual queue keys (PgUp / PgDn / End) work as before. Tested on ETS2
1.62. ATS uses the same engine but is not tested.

The truck's own position and heading come from the telemetry plugin SimSteer
already needs.

## From route to maneuvers (`simsteer/core/route.py`)

Plain geometry, no game access, tested on a route recorded from the game.

1. Project the truck on the route polyline: distance along the route and
   sideways offset. Too far from the route (the game is re-routing) means no
   guidance.
2. Walk ahead. A junction piece (prefab) with more than two nodes is a real
   choice. Compare where the route leaves it with the other ways out:
   - the route bends more than 35° through it: **turn** left or right;
   - the route leaves on the outer side of another way out that goes roughly
     the same direction: **exit** or **fork**, on that side;
   - the route is the straight way through: nothing to do.
3. Road curvature along the route (a Hermite curve through the nodes) gives a
   safe speed for what lies ahead, including ramps and turns the camera
   cannot see yet.

## Driving it (`simsteer/app/nav.py`, `runtime/loop.py`)

- **Lane before the maneuver.** From 20 s (at least 300 m) before an exit,
  fork or turn, pulse the lane-change desire toward that side, one lane at a
  time, while the model sees a lane on that side.
- **Taking the exit.** Where the exit lane opens, one more pulse toward the
  exit side moves the truck onto it. The model then follows the ramp.
- **Speed.** The route's curvature ahead caps the target speed
  (`v² κ ≤ max_lat_accel`, braking early enough at a comfortable rate), on top
  of what the model plans.
- **Turns and roundabouts.** The model does not turn at a junction by itself.
  Stage 2 steers along the route's curve through the junction and hands back
  to the model after it. See "Status" for what is verified.
- **HUD.** `NAV → exit right 420 m  dest 12.3 km`; "route unavailable" when
  the route cannot be read; the manual queue line when there is no route.
- **Manual wins.** A manual lane change (NumPad 4/6) or steering override
  goes before navigation. Navigation only acts while SimSteer is engaged.
- Setting `navigate` (default on) turns the automatic part off.

## Status

Filled in from the in-game verification, see the pull request.
