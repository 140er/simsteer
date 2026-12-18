"""Route geometry: where the truck is, what comes next, how fast."""

from __future__ import annotations

import math

import pytest

from simsteer.core.route import LINK_PREFAB, LINK_ROAD, RouteGuide, RouteNode, classify

NORTH = (0.0, -1.0)      # x east, z south: north is -z, east is to the right


def direction(deg_right_of_north: float) -> tuple[float, float]:
    a = math.radians(deg_right_of_north)
    return math.sin(a), -math.cos(a)


def node(x, z, heading=0.0, **kw) -> RouteNode:
    return RouteNode(x, z, *direction(heading), kw.pop("dist", 0.0), **kw)


def junction(leave: RouteNode, *branches) -> tuple[str, str, float] | None:
    entry = node(0, 0, link=LINK_PREFAB, branches=tuple(branches))
    return classify(entry, leave)


MAINLINE = (0.0, -200.0, *NORTH)
RAMP_RIGHT = (12.0, -200.0, *direction(8))
ONCOMING = (-15.0, -100.0, 0.0, 1.0)


def test_leaving_the_motorway_on_the_right_is_an_exit():
    kind, side, _ = junction(node(12, -200, 8), MAINLINE, ONCOMING)
    assert (kind, side) == ("exit", "right")


def test_staying_on_the_motorway_past_an_exit_is_no_maneuver():
    assert junction(node(0, -200), RAMP_RIGHT, ONCOMING) is None


def test_staying_on_the_motorway_where_its_right_lane_leaves():
    # The road that carries on has one lane less: its centre steps left.
    kind, side, _ = junction(node(-4.5, -200), RAMP_RIGHT, ONCOMING)
    assert (kind, side) == ("stay", "left")


def test_a_loop_of_the_route_does_not_capture_the_truck():
    # Out north, a U-turn, back south 30 m to the west of the way out.
    guide = RouteGuide([
        node(0, 0, link=LINK_ROAD), node(0, -300, link=LINK_ROAD),
        node(-30, -300, 180, link=LINK_ROAD), node(-30, 0, 180)])
    # 14 m left of the way out: nearer the way out, and facing along it.
    pos = guide.locate(-14.0, -150.0, *NORTH)
    assert pos.s == pytest.approx(150.0, abs=1.0) and pos.lateral == pytest.approx(-14.0, abs=0.1)
    # Nearer the way back, but still facing north: still on the way out.
    pos = guide.locate(-18.0, -160.0, *NORTH)
    assert pos.s == pytest.approx(160.0, abs=1.0)


def test_speed_cap_ignores_the_sideways_step_of_a_junction_piece():
    # A straight road whose centre line steps 10 m right inside a 15 m
    # junction piece (one road becoming two carriageways).
    guide = RouteGuide([
        node(0, 0, link=LINK_ROAD), node(0, -300, link=LINK_PREFAB),
        node(10, -315, link=LINK_ROAD), node(10, -600)])
    assert guide.speed_cap(250.0, 2.0, 1.2) > 40.0


def test_exit_on_the_left():
    kind, side, _ = junction(node(-12, -200, -8), MAINLINE)
    assert (kind, side) == ("exit", "left")


def test_a_split_where_both_roads_bend_away_is_a_fork():
    kind, side, _ = junction(node(-14, -200, -12), (14.0, -200.0, *direction(12)))
    assert (kind, side) == ("fork", "left")


@pytest.mark.parametrize("heading, side", [(90, "right"), (-90, "left")])
def test_a_junction_turn(heading, side):
    leave = node(30 if side == "right" else -30, -30, heading)
    kind, got, angle = junction(leave, (0.0, -60.0, *NORTH))
    assert (kind, got) == ("turn", side)
    assert angle == pytest.approx(math.radians(heading))


def test_a_curved_piece_without_another_way_out_is_just_road():
    assert junction(node(30, -30, 90)) is None


def test_a_joining_ramp_is_not_a_choice():
    # The slip road that merges in points back the way we came.
    assert junction(node(0, -200), (12.0, -10.0, *direction(172))) is None


def test_a_second_lane_node_of_the_same_road_is_not_a_choice():
    assert junction(node(0, -200), (1.0, -200.0, *NORTH)) is None


def route_with_exit() -> RouteGuide:
    return RouteGuide([
        node(0, 0, link=LINK_ROAD, dist=930),
        node(0, -500, link=LINK_PREFAB, dist=430, branches=(MAINLINE[:1] + (-700.0,) + NORTH,)),
        node(12, -700, 8, link=LINK_ROAD, dist=230),
        node(80, -900, 90),
    ])


def test_position_on_the_route():
    guide = route_with_exit()
    pos = guide.locate(3.0, -100.0, *NORTH)
    assert pos.s == pytest.approx(100.0, abs=0.5)
    assert pos.lateral == pytest.approx(3.0, abs=0.05)      # right of the centre line
    assert pos.heading_err == pytest.approx(0.0, abs=1e-6)
    # The game's own figure: 930 at the first node, 430 at the second.
    assert pos.remaining == pytest.approx(830.0, abs=0.5)
    assert guide.locate(-2.0, -100.0, *direction(10)).lateral == pytest.approx(-2.0, abs=0.05)
    assert guide.locate(-2.0, -100.0, *direction(10)).heading_err == pytest.approx(
        math.radians(10), abs=1e-3)


def test_far_from_the_route_is_no_position():
    assert route_with_exit().locate(300.0, -100.0, *NORTH) is None


def test_next_maneuver_and_its_distance():
    guide = route_with_exit()
    m = guide.next_maneuver(100.0)
    assert (m.kind, m.side) == ("exit", "right")
    assert m.s_start == pytest.approx(500.0, abs=0.5)
    assert guide.next_maneuver(m.s_end + 1.0) is None


def test_route_length_matches_the_road():
    # 500 m straight, a 200 m ramp piece, then a bend of about 230 m.
    assert route_with_exit().length == pytest.approx(930, rel=0.03)


def test_speed_cap_comes_down_toward_the_bend_and_not_on_the_straight():
    guide = route_with_exit()
    assert guide.speed_cap(0.0, 2.0, 1.2) > 40.0
    near = guide.speed_cap(690.0, 2.0, 1.2)
    far = guide.speed_cap(500.0, 2.0, 1.2)
    assert near < far < 40.0


def test_speed_cap_in_a_quarter_circle():
    # Radius about 100 m: v = sqrt(2 * 100), about 14 m/s at 2 m/s^2.
    guide = RouteGuide([node(0, 0, link=LINK_ROAD), node(100, -100, 90)])
    assert 10.0 < guide.speed_cap(80.0, 2.0, 1.2) < 18.0


def test_a_route_needs_two_nodes():
    with pytest.raises(ValueError):
        RouteGuide([node(0, 0)])


def test_junctions_of_a_route_recorded_in_the_game():
    """31 junction pieces of a 10 km route out of Amsterdam (ETS2 1.62),
    positions relative to the node the route enters by. The expected
    maneuvers were checked by hand against the geometry."""
    import json
    from pathlib import Path

    cases = json.loads((Path(__file__).parent / "fixtures" / "ets2_route_junctions.json").read_text())
    got = []
    for c in cases:
        entry = RouteNode(*c["entry"], 0.0, link=LINK_PREFAB,
                          branches=tuple(tuple(b) for b in c["branches"]))
        what = classify(entry, RouteNode(*c["leave"], 0.0))
        got.append(what and f"{what[0]} {what[1]}")
    assert got == [c["want"] for c in cases]
    assert [g for g in got if g] == [
        "exit right", "stay left", "exit right", "fork right", "stay left", "fork right",
        "fork right", "stay left", "exit right", "turn left", "fork right", "fork right",
        "turn right", "turn left"]
