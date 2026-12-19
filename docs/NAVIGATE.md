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
1.62. ATS uses the same engine but is not tested, so navigation is ETS2 only.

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

- **Lane before the maneuver.** From 45 s (at least 500 m) before an exit or
  fork, pulse the lane-change desire toward that side, one lane at a time,
  while the model sees a lane on that side. The exit lane, when it opens, is
  one more lane on that side.
- **A lane that leaves the road.** Where the road carries on but its outer
  lane turns into an exit ("keep left"), move one lane over, only from that
  lane.
- **Speed.** With `"navigate_speed": true` the route's curvature ahead caps
  the target speed (`v² κ ≤ 2 m/s²`, braking at 1.2 m/s², never under
  11 km/h), on top of what the model plans. Off by default, see "Status".
- **Turns.** The model does not turn at a junction by itself. With
  `"navigate_turns": true` SimSteer steers a junction turn along the route's
  curve, in the lane it was in, and hands back to the model after it. Off by
  default, see "Status".
- **HUD.** `NAV → exit right 420 m  dest 12.3 km`; "route unavailable" when
  the route cannot be read; the manual queue line when there is no route.
- **Manual wins.** A manual lane change (NumPad 4/6) or steering override
  goes before navigation. Navigation only acts while SimSteer is engaged.
- Setting `navigate` (default on) turns the automatic part off;
  `navigate_speed` and `navigate_turns` (both default off) add the speed cap
  and turn steering.

## Status

Driven on a Windows test machine, ETS2 1.62.4.2, a job route out of
Amsterdam (A10, A9, toward Eindhoven), SimSteer engaged, 58 to 72 km/h, no
traffic, no key pressed for navigation. Logs and the videos are private, see
the pull request.

| | result |
|---|---|
| read the route, follow re-routes | works; 138 nodes, 31 junction pieces, total within the game's own figure |
| HUD maneuver and distance | works |
| exit right from the middle lane (1.1 km) | taken: one lane change 850 m before, then the exit |
| keep left where the right lane leaves (2.4 km) | done: one lane change left |
| exit right from the far left of four lanes (3.8 km) | three lane changes right every time; the exit itself taken in 3 of 5 drives. Its lane opens 40 to 90 m before the junction (see below) |
| splits and lane drops from 6.8 to 9.0 km | followed |
| exit right 280 m after a "keep left" (9.3 km) | **missed**: no room for two lane changes; the game re-routed |
| junction turn, route steering (once) | **failed**: the truck came in at 25 km/h and ran wide. Off by default |
| speed cap | followed by the test setup's pedals, not by SimSteer's own (see below). Off by default |

Not done, known gaps:

- **Turns and roundabouts.** A turn is found and shown, and the speed cap
  slows for it, but steering it does not work yet. A roundabout that is one
  junction piece cannot be steered from its nodes at all: that needs the
  piece's inner curves, which are not read yet.
- **Maneuvers close together** on opposite sides are planned one at a time.
- **An exit lane that opens late.** The last lane change has to be asked
  for in the few seconds between the lane appearing and the junction. A
  lane must be seen two frames in a row (one frame is often a shoulder),
  and within 200 m of an exit or fork the spacing between lane changes
  drops from 8 to 3 s. A capture stall in that window still loses it.
- **Two-way roads.** A node does not say which way traffic runs, so the
  start of a dual carriageway shows as "keep right". Harmless: there is no
  lane to move to.
- **Lane changes do not look at traffic.** Nor do traffic lights or
  priority exist for navigation.
- **Speed limits** are not part of this (see the set-speed work).
- **SimSteer's own pedals** were not what held the speed in these drives:
  the test profile binds the pedals to a separate test gamepad, which held
  the set speed or the route cap, whichever was lower. Left to the model's own speed plan
  SimSteer braked to a stop for a tunnel mouth, which is not navigation.
- **Game updates** can move the memory layout. Then the HUD says "route
  unavailable" and the manual queue keys work as before. ATS is not
  supported.
