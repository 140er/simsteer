"""Route navigation: the navigator's requests and the reader of the
game's route."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from simsteer.app.nav import (
    ROUTE_LANE_CHANGE_GAP_S,
    RouteNavigator,
    lanes_beside,
)
from simsteer.core.control import ControllerConfig, LongitudinalController
from simsteer.core.route import LINK_PREFAB, LINK_ROAD, RouteNode
from simsteer.runtime.telemetry import ets2_route
from simsteer.runtime.telemetry.ets2_route import RouteReader, RouteReadError, compile_pattern
from simsteer.runtime.telemetry.scs_shm import OFF_WORLD_PLACEMENT, ScsTelemetry
from test_live_run_fixes import healthy_decoded

LEFT, RIGHT = 3, 4
NORTH = (0.0, -1.0)


def exit_route(side: str = "right") -> tuple[RouteNode, ...]:
    """1 km of motorway north, then an exit, then the ramp."""
    off = 12.0 if side == "right" else -12.0
    lean = math.radians(8.0 if side == "right" else -8.0)
    return (
        RouteNode(0, 0, *NORTH, 1500, link=LINK_ROAD),
        RouteNode(0, -1000, *NORTH, 500, link=LINK_PREFAB, branches=((0.0, -1200.0, *NORTH),)),
        RouteNode(off, -1200, math.sin(lean), -math.cos(lean), 300, link=LINK_ROAD),
        RouteNode(off * 2, -1500, math.sin(lean), -math.cos(lean), 0),
    )


def navigator(side: str = "right") -> RouteNavigator:
    nav = RouteNavigator()
    nav.set_route(1, exit_route(side), "ok")
    return nav


def tick(nav, z, t=0.0, lanes=(True, True), v=25.0, x=0.0):
    """Two model frames, 50 ms apart, seeing the same lanes: a lane
    beside ours counts once it is seen two frames in a row."""
    nav.tick((x, z + 1.25, *NORTH), v, t - 0.05, lanes, hold_s=2.5)
    return nav.tick((x, z, *NORTH), v, t, lanes, hold_s=2.5)


def lane_lines(ys, probs=(0.9, 0.9, 0.9, 0.9)):
    lines = np.zeros((4, 33, 2))
    for i, y in enumerate(ys):
        lines[i, :, 0] = y
    return lines, np.asarray(probs)


def test_lane_beside_needs_a_seen_line_a_lane_away():
    assert lanes_beside(*lane_lines((-5.4, -1.8, 1.8, 5.4))) == (True, True)
    # The far right line hugs the near one: a shoulder, not a lane.
    assert lanes_beside(*lane_lines((-5.4, -1.8, 1.8, 2.6))) == (True, False)
    assert lanes_beside(*lane_lines((-5.4, -1.8, 1.8, 5.4), (0.1, 0.9, 0.9, 0.9))) == (False, True)
    assert lanes_beside(*lane_lines((-12.0, -1.8, 1.8, 5.4))) == (False, True)


def test_no_request_far_from_the_exit():
    nav = navigator()
    assert tick(nav, -100, v=10.0) is None       # 900 m to go, 45 s would be 450 m
    assert nav.maneuver.label() == "exit right"
    assert nav.distance_m == pytest.approx(900, abs=1)


def test_requests_the_exit_side_inside_the_preparation_distance():
    nav = navigator()
    assert tick(nav, -600) == RIGHT            # 400 m to go at 25 m/s: inside 45 s
    assert nav.lane_changes == 1


def test_exit_on_the_left_requests_left():
    assert tick(navigator("left"), -600) == LEFT


def test_a_lane_seen_for_one_frame_is_not_enough():
    nav = navigator()
    assert nav.tick((0.0, -600.0, *NORTH), 25.0, 0.0, (True, True), 2.5) is None
    assert nav.tick((0.0, -601.0, *NORTH), 25.0, 0.05, (True, False), 2.5) is None
    assert nav.tick((0.0, -602.0, *NORTH), 25.0, 0.10, (True, True), 2.5) is None
    assert nav.tick((0.0, -603.0, *NORTH), 25.0, 0.15, (True, True), 2.5) == RIGHT
    assert nav.lane_changes == 1


def test_the_exit_lane_near_the_junction_needs_a_shorter_wait():
    # A lane change 140 m before the exit, then the exit lane opens 60 m
    # before it, 4 s later: let it through (the motorway gap is 8 s).
    nav = navigator()
    assert tick(nav, -860, t=0.0) == RIGHT              # 140 m to go
    assert tick(nav, -900, t=2.9) is None               # hold over, inside 3 s
    assert tick(nav, -940, t=4.0) == RIGHT              # 60 m to go
    assert nav.lane_changes == 2
    # Farther out the motorway spacing still holds.
    nav = navigator()
    assert tick(nav, -600, t=0.0) == RIGHT              # 400 m to go
    assert tick(nav, -700, t=4.0) is None               # 300 m: 8 s spacing


def test_no_request_without_a_lane_on_that_side():
    nav = navigator()
    assert tick(nav, -600, lanes=(True, False)) is None
    assert nav.lane_changes == 0


def test_request_is_held_then_released_and_spaced():
    nav = navigator()
    assert tick(nav, -600, t=0.0) == RIGHT
    assert tick(nav, -620, t=2.0) == RIGHT
    assert tick(nav, -640, t=2.6) is None                       # hold over
    assert tick(nav, -700, t=ROUTE_LANE_CHANGE_GAP_S - 0.1) is None
    assert tick(nav, -720, t=ROUTE_LANE_CHANGE_GAP_S + 0.1) == RIGHT
    assert nav.lane_changes == 2


def test_takes_the_exit_lane_when_it_opens_inside_the_junction():
    nav = navigator()
    assert tick(nav, -900, lanes=(True, False)) is None         # already rightmost
    assert tick(nav, -1050, t=1.0, lanes=(True, True)) == RIGHT  # the exit lane
    assert nav.distance_m == 0.0


def stay_route() -> tuple[RouteNode, ...]:
    """The motorway carries on, its right lane leaves with an exit: the
    centre line of what carries on steps 4.5 m to the left."""
    lean = math.radians(15)
    return (
        RouteNode(0, 0, *NORTH, 1500, link=LINK_ROAD),
        RouteNode(0, -1000, *NORTH, 500, link=LINK_PREFAB,
                  branches=((9.8, -1058.5, math.sin(lean), -math.cos(lean)),)),
        RouteNode(-4.5, -1060, *NORTH, 440, link=LINK_ROAD),
        RouteNode(-4.5, -1500, *NORTH, 0),
    )


def test_leaves_the_lane_that_turns_into_an_exit_only_from_that_lane():
    nav = RouteNavigator()
    nav.set_route(1, stay_route(), "ok")
    assert tick(nav, -600, lanes=(True, True)) is None      # a middle lane: fine
    assert nav.maneuver.kind == "stay" and nav.maneuver.label() == "keep left"
    assert tick(nav, -620, t=1.0, lanes=(True, False)) == LEFT   # the outer lane
    assert tick(nav, -800, t=20.0, lanes=(True, True)) is None   # one lane over is enough
    assert nav.lane_changes == 1


def test_nothing_after_the_junction():
    nav = navigator()
    assert tick(nav, -1300, x=16.0) is None
    assert nav.maneuver is None
    assert nav.hud_line().startswith("NAV follow the road")


def test_off_route_and_no_pose_give_no_guidance():
    nav = navigator()
    assert tick(nav, -600, x=500.0) is None
    assert not nav.active and nav.hud_line() == "NAV off route"
    assert nav.tick(None, 25.0, 0.0, (True, True), 2.5) is None
    assert nav.speed_cap == math.inf


def test_a_new_route_replaces_the_old_one_and_none_clears_it():
    nav = navigator()
    tick(nav, -600)
    nav.set_route(2, exit_route("left"), "ok")
    assert tick(nav, -600, t=20.0) == LEFT
    nav.set_route(3, None, "no route set")
    assert tick(nav, -600, t=40.0) is None
    assert nav.hud_line() == "NAV no route set" and nav.hud_chip() == ""


def test_hud_names_the_maneuver_and_the_destination():
    nav = navigator()
    tick(nav, -600)
    assert nav.hud_chip() == "→ exit right 400 m"
    line = nav.hud_line()
    assert "exit right" in line and "400 m" in line and "dest 0.9 km" in line and "LANE →" in line


def test_route_speed_cap_limits_the_longitudinal_target():
    cfg = ControllerConfig()
    decoded = healthy_decoded()
    decoded.plan[:, 3] = 20.0
    decoded.plan[:, 6] = 0.5
    free = LongitudinalController(cfg)
    free.compute(decoded, 20.0)
    capped = LongitudinalController(cfg)
    capped.route_speed_cap = 10.0
    throttle, brake = capped.compute(decoded, 20.0)
    assert capped.last_v_target == pytest.approx(10.0)
    assert capped.last_a_cmd < 0 <= free.last_a_cmd
    assert throttle == 0.0 and brake > 0.0


def test_world_pose_reads_position_and_heading(monkeypatch):
    tel = ScsTelemetry.__new__(ScsTelemetry)
    buf = bytearray(OFF_WORLD_PLACEMENT + 48)
    # Heading a quarter turn: west, in the game's counter-clockwise turns.
    struct.pack_into("<4d", buf, OFF_WORLD_PLACEMENT, -18858.0, 12.6, -11802.0, 0.25)
    tel._mm = buf
    monkeypatch.setattr(ScsTelemetry, "available", property(lambda self: True))
    x, z, hx, hz = tel.world_pose()
    assert (x, z) == (-18858.0, -11802.0)
    assert (hx, hz) == pytest.approx((-1.0, 0.0), abs=1e-9)


# ----- the reader, against a small made-up process image -----

class FakeGame:
    """Memory laid out like the game's: code with the two patterns, a
    controller, a GPS manager, a route task, items, nodes and pieces."""

    base = 0x140000000
    GPS_OFFSET = 0x3BC0

    def __init__(self) -> None:
        self.blocks: dict[int, bytearray] = {}
        self.heap = 0x20000000
        code = bytearray(0x3000)
        self.ctrl_ptr_at = self.base + 0x2000
        at = 0x100           # mov rax, [rip+rel] ...
        code[at:at + 16] = bytes.fromhex("488b05") + struct.pack(
            "<i", self.ctrl_ptr_at - (self.base + at + 7)) + bytes.fromhex(
                "488b08488b01488b80")
        at = 0x900           # lea rcx, [rax+gps] ...
        code[at:at + 18] = (bytes.fromhex("488d88") + struct.pack("<I", self.GPS_OFFSET)
                            + bytes.fromhex("4885c97410488b01488d54"))
        self.blocks[self.base] = code
        self.size = len(code)
        self.ctrl = self.alloc(self.GPS_OFFSET + 0x100)
        self.poke(self.ctrl_ptr_at, struct.pack("<Q", self.ctrl))

    def alloc(self, size: int) -> int:
        at = self.heap
        self.blocks[at] = bytearray(size)
        self.heap += (size + 0xFFF) & ~0xFFF
        return at

    def _find(self, address: int, size: int):
        for start, block in self.blocks.items():
            if start <= address and address + size <= start + len(block):
                return block, address - start
        return None

    def read(self, address: int, size: int) -> bytes | None:
        hit = self._find(address, size)
        return None if hit is None else bytes(hit[0][hit[1]:hit[1] + size])

    def poke(self, address: int, data: bytes) -> None:
        block, off = self._find(address, len(data))
        block[off:off + len(data)] = data

    def piece(self, item_type: int) -> int:
        at = self.alloc(0x200)
        self.poke(at + ets2_route.KDOP_ITEM_TYPE, bytes([item_type]))
        return at

    def node(self, x: float, z: float, yaw_right_deg: float, back: int, fwd: int, uid: int) -> int:
        at = self.alloc(ets2_route.NODE_SIZE)
        a = -math.radians(yaw_right_deg) / 2           # rotation about the up axis
        self.poke(at, struct.pack("<3iI4f3Q", round(x * 256), 0, round(z * 256), 0,
                                  math.cos(a), 0.0, math.sin(a), 0.0, back, fwd, uid))
        return at

    def set_route(self, entries: list[tuple[int, float]]) -> None:
        items = self.alloc(max(1, len(entries)) * ets2_route.ITEM_SIZE)
        for i, (node, total) in enumerate(entries):
            self.poke(items + i * ets2_route.ITEM_SIZE, struct.pack("<Q", node))
            self.poke(items + i * ets2_route.ITEM_SIZE + ets2_route.ITEM_TOTAL_DISTANCE,
                      struct.pack("<f", total))
        task = self.alloc(0x160)
        self.poke(task + ets2_route.OFF_PHYSICAL_ITEMS + 8, struct.pack("<QQ", items, len(entries)))
        self.poke(self.ctrl + self.GPS_OFFSET + ets2_route.OFF_ROUTE_TASK, struct.pack("<Q", task))


@pytest.fixture
def game() -> FakeGame:
    g = FakeGame()
    road_a, prefab, road_b = g.piece(LINK_ROAD), g.piece(LINK_PREFAB), g.piece(LINK_ROAD)
    # Driven north along road_a, right through the prefab, then east on
    # road_b, which was laid the other way round (against its nodes).
    n0 = g.node(0, 0, 0, 0, road_a, 10)
    n1 = g.node(0, -500, 0, road_a, prefab, 11)
    n2 = g.node(30, -530, -90, road_b, prefab, 12)       # points west, into the prefab
    n3 = g.node(400, -530, -90, 0, road_b, 13)
    g.set_route([(n0, 930.0), (n1, 430.0), (n2, 380.0), (n3, 0.0)])
    return g


def test_patterns_compile_with_wildcards():
    assert compile_pattern("48 8b ? 05").fullmatch(b"\x48\x8b\x0a\x05")
    assert not compile_pattern("48 8b ? 05").fullmatch(b"\x48\x8c\x0a\x05")


def test_reads_the_route_with_travel_directions_and_piece_types(game):
    reader = RouteReader(game)
    where = reader.route_array()
    assert where is not None and where[1] == 4
    nodes = reader.read_nodes(*where)
    assert [(n.x, n.z, n.uid) for n in nodes] == [
        (0, 0, 10), (0, -500, 11), (30, -530, 12), (400, -530, 13)]
    assert [n.link for n in nodes] == [LINK_ROAD, LINK_PREFAB, LINK_ROAD, 0]
    assert [n.dist_to_end for n in nodes] == [930.0, 430.0, 380.0, 0.0]
    north, east = (0.0, -1.0), (1.0, 0.0)
    for n, want in zip(nodes, (north, north, east, east)):
        assert (n.dx, n.dz) == pytest.approx(want, abs=1e-6)


def test_no_route_set_reads_as_none(game):
    game.poke(game.ctrl + game.GPS_OFFSET + ets2_route.OFF_ROUTE_TASK, bytes(8))
    assert RouteReader(game).route_array() is None


def test_an_unreadable_junction_fails_the_route_instead_of_hiding_it(game):
    reader = RouteReader(game)
    data, count = reader.route_array()
    prefab = None
    for start, block in game.blocks.items():
        if len(block) == 0x200 and block[ets2_route.KDOP_ITEM_TYPE] == LINK_PREFAB:
            prefab = start
    # The prefab lists a node that is not there.
    game.poke(prefab + ets2_route.PREFAB_NODES, struct.pack("<Q", 0xBAD00000))
    with pytest.raises(RouteReadError, match="unreadable"):
        reader.read_nodes(data, count)


def test_unknown_game_version_is_an_error(game):
    game.blocks[game.base][0x900:0x912] = bytes(18)
    with pytest.raises(RouteReadError, match="not supported"):
        RouteReader(game).route_array()


def test_implausible_routes_are_refused(game):
    reader = RouteReader(game)
    data, count = reader.route_array()
    # Distances that grow toward the destination are not a route.
    game.poke(data + 2 * ets2_route.ITEM_SIZE + ets2_route.ITEM_TOTAL_DISTANCE,
              struct.pack("<f", 5000.0))
    with pytest.raises(RouteReadError, match="distances"):
        reader.read_nodes(data, count)
    # A node pointer into nowhere.
    game.poke(data, struct.pack("<Q", 0xDEAD0000))
    with pytest.raises(RouteReadError, match="unreadable"):
        reader.read_nodes(data, count)
    task = struct.unpack("<Q", game.read(
        game.ctrl + game.GPS_OFFSET + ets2_route.OFF_ROUTE_TASK, 8))[0]
    game.poke(task + ets2_route.OFF_PHYSICAL_ITEMS + 16, struct.pack("<Q", 10**6))
    with pytest.raises(RouteReadError, match="plausible"):
        reader.route_array()


# ----- steering a junction turn along the route -----

def turn_route(side: str = "right") -> tuple[RouteNode, ...]:
    """North for 200 m, a junction turn of 90 degrees, then 200 m on."""
    sx = 1.0 if side == "right" else -1.0
    return (
        RouteNode(0, 0, *NORTH, 440, link=LINK_ROAD),
        RouteNode(0, -200, *NORTH, 240, link=LINK_PREFAB, branches=((0.0, -240.0, *NORTH),)),
        RouteNode(sx * 20, -220, sx, 0.0, 200, link=LINK_ROAD),
        RouteNode(sx * 220, -220, sx, 0.0, 0),
    )


def drive_turn(side: str, offset: float, speed: float = 5.0):
    """A point that steers exactly the curvature it is told (bicycle
    model without lag), started in its lane before the turn."""
    nav = RouteNavigator()
    nav.set_route(1, turn_route(side), "ok")
    x, z, heading = offset, -120.0, 0.0        # heading: radians right of north
    dt, worst, weights = 0.05, 0.0, []
    for i in range(int(200 / speed / dt)):
        hx, hz = math.sin(heading), -math.cos(heading)
        nav.tick((x, z, hx, hz), speed, i * dt, (False, False), 2.5)
        weights.append(nav.steer_weight)
        # Left-positive curvature turns the heading (right positive) down.
        heading -= nav.steer_weight * nav.steer_curvature * speed * dt
        x += hx * speed * dt
        z += hz * speed * dt
        if nav.position is not None and nav.steer_weight >= 1.0:
            worst = max(worst, abs(nav.position.lateral - offset))
    return nav, (x, z, heading), worst, weights


@pytest.mark.parametrize("side", ["right", "left"])
def test_route_steering_takes_the_turn_in_its_lane(side):
    nav, (x, z, heading), worst, weights = drive_turn(side, offset=2.0)
    sx = 1.0 if side == "right" else -1.0
    assert nav.guide.maneuvers[0].label() == f"turn {side}"
    assert max(weights) == 1.0 and weights[0] == 0.0 and weights[-1] == 0.0
    # Out on the new road and heading along it. While the route steered,
    # the truck stayed in the lane it started in (2 m right of the centre).
    assert sx * x > 60.0
    assert heading == pytest.approx(sx * math.pi / 2, abs=0.05)
    assert worst < 0.6


def test_route_steering_only_acts_around_a_turn():
    nav = navigator()                       # an exit, not a turn
    for z in (-600, -990, -1100):
        tick(nav, z, t=-z / 25.0)
        assert nav.steer_weight == 0.0
    nav = RouteNavigator()
    nav.set_route(1, turn_route(), "ok")
    nav.tick((2.0, -100.0, *NORTH), 5.0, 0.0, (False, False), 2.5)
    assert nav.steer_weight == 0.0          # 100 m before the junction
    nav.tick((2.0, -185.0, *NORTH), 5.0, 1.0, (False, False), 2.5)
    assert nav.steer_weight == 1.0
    assert "TURN 100%" in nav.hud_line()


def test_route_speed_cap_is_off_unless_asked_for():
    nav = RouteNavigator()
    nav.set_route(1, turn_route(), "ok")
    nav.tick((2.0, -203.0, *NORTH), 8.0, 0.0, (False, False), 2.5)
    assert nav.active and nav.speed_cap == math.inf
    assert "cap" not in nav.hud_line()


def test_route_speed_cap_slows_for_the_turn_but_keeps_rolling():
    nav = RouteNavigator(limit_speed=True)
    nav.set_route(1, turn_route(), "ok")
    nav.tick((2.0, -20.0, *NORTH), 20.0, 0.0, (False, False), 2.5)
    far = nav.speed_cap
    nav.tick((2.0, -203.0, *NORTH), 8.0, 1.0, (False, False), 2.5)
    assert 3.0 <= nav.speed_cap < 8.0 < far


def test_lateral_controller_blends_in_the_route_curvature():
    from simsteer.core.control import LateralController

    def axis(weight):
        ctrl = LateralController(ControllerConfig())
        out = ctrl.compute(healthy_decoded(), 5.0, route_curvature=-0.05, route_weight=weight)
        return out, ctrl
    straight, ctrl0 = axis(0.0)
    turning, ctrl1 = axis(1.0)
    assert ctrl1.last_curvature == pytest.approx(-0.05)
    assert abs(turning) > abs(straight) + 0.05
    assert ctrl1.last_in_lane_change and not ctrl0.last_in_lane_change


def test_a_failing_reader_drops_the_route_instead_of_keeping_an_old_one(monkeypatch):
    from simsteer.runtime.telemetry.ets2_route import Ets2Route

    class Memory:
        closed = False

        def alive(self):
            return True

        def close(self):
            self.closed = True

    memory = Memory()
    source = Ets2Route(open_memory=lambda: memory)
    source._publish(exit_route(), "ok")
    assert source.route[1] is not None

    def boom(self):
        source.close()                  # one pass of the loop is enough
        raise struct.error("short read")
    monkeypatch.setattr(RouteReader, "route_array", boom)
    monkeypatch.setattr(ets2_route, "POLL_S", 0.0)
    monkeypatch.setattr(source._stop, "wait", lambda timeout=None: source._stop.is_set())
    source._run()
    generation, nodes = source.route
    assert nodes is None and source.status.startswith("route unavailable")
    assert memory.closed


def test_a_game_process_that_cannot_be_read_is_closed_again(monkeypatch):
    import ctypes

    closed = []

    class Dll:
        def __init__(self, name, use_last_error=False):
            def fn(result):
                def call(*args):
                    return result
                return call
            self.OpenProcess = fn(1234)
            self.ReadProcessMemory = fn(0)
            self.GetExitCodeProcess = fn(0)
            self.CloseHandle = lambda handle: closed.append(handle)
            self.EnumProcessModules = fn(0)      # the module list cannot be read
            self.GetModuleInformation = fn(0)

    monkeypatch.setattr(ctypes, "WinDLL", Dll, raising=False)
    with pytest.raises(RouteReadError):
        ets2_route.ProcessMemory(42)
    assert closed == [1234]
