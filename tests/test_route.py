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
    assert pos.remaining == pytest.approx(guide.length - 100.0, abs=0.5)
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
