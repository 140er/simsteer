"""Verify the SCS telemetry plugin is working.

Run this with ETS2 loaded into a save (truck in world). It opens the
shared memory and prints speed, RPM, and steering input every 200 ms
until you Ctrl+C, followed by a second line with the posted speed limit,
cruise control, blinkers, trailer, cargo, fuel range, next rest stop and
route. If you see speed change as you drive, telemetry is wired up
correctly.

    python -m tools.test_telemetry
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simsteer.runtime.telemetry.scs_shm import (
    OFF_GAME, OFF_PLUGIN_REV, OFF_TIME, OFF_TRUCK_ENGINE_RPM,
    ScsTelemetry,
)


def _show(value, fmt: str = "") -> str:
    return "-" if value is None else format(value, fmt)


def _extras_line(tel: ScsTelemetry) -> str:
    limit, cruise = tel.speed_limit_mps(), tel.cruise_set_mps()
    blinkers = "".join(c for c, on in (("L", tel.blinker_left()),
                                       ("R", tel.blinker_right())) if on) or "-"
    return (f"           limit {_show(limit and limit * 3.6, '.0f')} km/h"
            f"  cruise {_show(cruise and cruise * 3.6, '.0f')} km/h"
            f" ({_show(tel.cruise_active())})  blinkers {blinkers}"
            f"  trailer {_show(tel.trailer_attached())}"
            f"  cargo {_show(tel.cargo_mass_kg(), '.0f')} kg"
            f"  fuel range {_show(_km(tel.fuel_range_m()), '.0f')} km"
            f"  rest {_show(_minutes(tel.rest_stop_s()), '.0f')} min"
            f"  route {_show(_km(tel.nav_distance_m()), '.1f')} km"
            f" / {_show(_minutes(tel.nav_time_s()), '.0f')} min")


def _km(metres):
    return None if metres is None else metres / 1000.0


def _minutes(seconds):
    return None if seconds is None else seconds / 60.0


def main() -> int:
    tel = ScsTelemetry()
    if not tel.available:
        print("Telemetry NOT available. Check that:")
        print("  1. ETS2 is running and you're loaded into a game (truck in world)")
        print("  2. scs-telemetry.dll is in <ETS2>/bin/win_x64/plugins/")
        print("  3. game.log.txt mentions scs-telemetry loading")
        return 1

    # Header info — only need to read once.
    import struct
    mm = tel._mm
    plugin_rev = struct.unpack_from("<I", mm, OFF_PLUGIN_REV)[0]
    game = struct.unpack_from("<I", mm, OFF_GAME)[0]
    game_name = {0: "unknown", 1: "ETS2", 2: "ATS"}.get(game, f"game={game}")
    print(f"plugin revision: {plugin_rev}    game: {game_name}")
    print()
    print(f"{'time':>10} {'speed m/s':>10} {'km/h':>7} {'rpm':>7} "
          f"{'gameSteer':>11} {'userSteer':>11}")

    try:
        while True:
            t = struct.unpack_from("<Q", mm, OFF_TIME)[0]
            speed = tel.speed_mps()
            rpm = struct.unpack_from("<f", mm, OFF_TRUCK_ENGINE_RPM)[0]
            gs = tel.game_steer()
            us = tel.user_steer()
            kph = (speed or 0.0) * 3.6
            print(f"{t:>10} {speed:>10.2f} {kph:>7.1f} {rpm:>7.0f} "
                  f"{(gs or 0):>+11.3f} {(us or 0):>+11.3f}")
            print(_extras_line(tel))
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        tel.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
