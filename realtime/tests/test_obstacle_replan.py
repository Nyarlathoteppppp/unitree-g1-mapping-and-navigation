"""Saved destinations on a persistent grid overlaid with fresh 5 cm scans. No robot or IPC."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from realtime.config import g1
from realtime.geometry import make, rot
from realtime.mapping.global_grid import FREE, OBSTACLE, UNKNOWN, GlobalGrid
from realtime.navigation.navigator import LocalNavigator, Mode
from realtime.runtime.map_server import MapServer
from realtime.runtime.messages import Guidance
from realtime.runtime.processes import Mapping

from .test_safety_and_planner import Room, active, healthy, wall


def room(half_wall=0):
    r = Room(8)
    if half_wall:
        r.box(-.1, -half_wall, .1, half_wall)
    return r.view()


def office(saved=None, start=-2.):
    m = Mapping.__new__(Mapping)
    m.map = s = MapServer(g1.core_config())
    s.frame = s.home = "office"
    T = make(t=[start, 0., 0.])
    grid = GlobalGrid()
    grid.add(grid.make_patch(0, saved or room(), T), T)
    s.grid = GlobalGrid.from_arrays(grid.arrays(), [T])
    s.packet = SimpleNamespace(T_odom_imu=T, T_imu_body=np.eye(4), session=1., t=0., trusted=True)
    m.detector = m.autosave = None
    m.odom = SimpleNamespace(channel=None)
    m.inbox = SimpleNamespace(reply=lambda q, result: setattr(m, "answer", result))
    m._request(dict(do="goto", frame="office", label="饮水机", x=2., y=0., yaw=0.), now=0.)
    assert m.answer["ok"]
    return m


def update(m, nav, view, t):
    s = m.map
    s.packet.t, s.packet.local = t, view
    s.background(t)
    nav.accept(Guidance.read(s.guidance(t).buffer()))
    return nav.step(t, view, s.packet.T_odom_imu, np.zeros(3), .15)


def test_live_wall_detours_and_then_clears_without_rewriting_saved_grid():
    m = office()
    s, nav = m.map, LocalNavigator(m.map.cfg.navigator)
    direct = update(m, nav, room(), 1.).global_path
    assert np.abs(direct[:, 1]).max() < .05
    saved = s.grid.state.copy()
    out = update(m, nav, room(.65), 1.6)
    path = out.global_path
    np.testing.assert_allclose(path[[0, -1]], [[-2, 0], [2, 0]])
    crossing = path[np.abs(path[:, 0]) < .1]
    assert len(crossing) and np.abs(crossing[:, 1]).min() > .65 + s.cfg.navigator.grid.inscribed
    assert out.mode == Mode.GOTO and out.command.any()
    np.testing.assert_allclose(update(m, nav, room(), 2.2).global_path, direct)
    np.testing.assert_array_equal(s.grid.state, saved)


@pytest.mark.parametrize("start", [-2., -.59])
def test_wall_across_all_known_ground_stops_even_during_recovery_and_resumes(start):
    m = office(start=start)
    s, nav, gate = m.map, LocalNavigator(m.map.cfg.navigator), active()
    clear, blocked = room(), room(4.)
    moving = update(m, nav, clear, 1.3)
    assert moving.command[0] > 0
    # New local scan arrives before the global planner's next cycle.
    stale = nav.step(1.4, blocked, s.packet.T_odom_imu, np.zeros(3), .15)
    assert not stale.command.any()
    for t in (2., 2.6, 4.1, 4.2, 9., 25.):
        out = update(m, nav, blocked, t)
        assert s.planner.path is None and out.mode == Mode.WAITING
        assert not out.command.any()
        assert not gate.step(healthy(t, command=out.command)).command.any()
    resumed = update(m, nav, clear, 26.)
    assert resumed.mode == Mode.GOTO and resumed.command[0] > 0
    assert gate.step(healthy(26., command=resumed.command)).command[0] > 0
    # Ordinary exploration goals retain the original permission to plan into the unknown rim.
    s.planner.go_to([2, 0])
    out = update(m, nav, blocked, 27.)
    assert np.abs(out.global_path[:, 1]).max() > 4.0


def test_raw_returns_stop_a_previously_released_forward_command():
    m, gate = office(), active()
    moving = update(m, LocalNavigator(m.map.cfg.navigator), room(), 1.3)
    assert moving.command[0] > 0
    protected = gate.step(healthy(1.32, command=moving.command, points_body=wall((.43, -1.), (.43, 1.))))
    assert not protected.command.any() and "protective_stop" in protected.reasons


@pytest.mark.parametrize("x, issue", [(-2., "start"), (2., "goal")])
def test_report_blocked_endpoint_and_clear_reason_after_replan(x, issue):
    m = office()
    nav = LocalNavigator(m.map.cfg.navigator)
    obstacle = Room(8).box(x-.15, -.3, x+.15, .3).view()
    out = update(m, nav, obstacle, 1.3)
    assert out.mode == Mode.WAITING and not out.command.any()
    assert m.map.planner.path_issue == issue
    update(m, nav, room(), 2.)
    assert m.map.planner.path is not None and not m.map.planner.path_issue


def test_near_free_scan_overrides_a_person_in_the_old_map_but_unknown_does_not():
    saved = Room(8).box(-.1, -.3, .1, .3).view()
    m = office(saved)
    nav = LocalNavigator(m.map.cfg.navigator)
    unseen = Room(8).box(-.2, -.4, .2, .4, value=UNKNOWN).view()
    assert np.abs(update(m, nav, unseen, 1.).global_path[:, 1]).max() > .55
    assert np.abs(update(m, nav, room(), 1.6).global_path[:, 1]).max() < .05
    assert saved.state[80, 80] == OBSTACLE


def test_previous_route_is_not_retained_when_a_gap_becomes_unknown():
    unseen = Room(8).box(-.1, -.25, .1, .25, value=UNKNOWN).view()
    m = office(unseen)
    nav = LocalNavigator(m.map.cfg.navigator)
    # A fresh observation temporarily fills a hole in the saved grid.
    direct = update(m, nav, room(), 1.).global_path
    assert np.abs(direct[:, 1]).max() < .05
    # The shortcut is now unknown; its small cost advantage cannot justify reuse.
    path = update(m, nav, unseen, 1.6).global_path
    crossing = path[np.abs(path[:, 0]) < .1]
    assert len(crossing) and np.abs(crossing[:, 1]).min() >= .25


def test_blocked_destination_is_not_snapped_to_a_nearby_cell():
    m = office()
    v = Room(8).box(1.9, -.1, 2.1, .1).view()
    out = update(m, LocalNavigator(m.map.cfg.navigator), v, 1.)
    assert out.mode == Mode.WAITING and m.map.planner.path is None and not out.command.any()


def test_frame_survives_correction_and_restart_but_named_trip_needs_a_new_order():
    m = office()
    s, nav = m.map, LocalNavigator(m.map.cfg.navigator)
    s.planner.follow(lambda _: np.eye(4))
    update(m, nav, room(), 1.)
    g = Guidance.read(s.guidance(1.).buffer())
    assert g.goal.place_frame == "office"
    for bad in [replace(g, frame="elsewhere"), replace(g, localised=False)]:
        nav.accept(bad)
        assert not nav.step(1.1, room(), s.packet.T_odom_imu, np.zeros(3), .15).command.any()
    resumed = MapServer(s.cfg)
    resumed.resume(g, 1.2)
    assert resumed.frame == "office" and resumed.planner.goal is None
    resumed.packet, resumed.grid = s.packet, s.grid
    m.map = resumed
    assert not update(m, nav, room(), 1.5).command.any()
    m._request(dict(do="goto", frame="office", label="饮水机", x=2., y=0., yaw=0.), now=1.5)
    assert m.answer["ok"]
    assert update(m, nav, room(4.), 2.).mode == Mode.WAITING
    assert update(m, nav, room(), 3.).mode == Mode.GOTO


def test_restart_keeps_both_report_and_guidance_numbers_reserved():
    m = office()
    g = Guidance.read(m.map.guidance(1.).buffer())
    for reported in (0, g.goal.id + 3):
        for previous in (g.goal, replace(g.goal, place_frame=None), None):
            resumed = MapServer(m.map.cfg)
            resumed.planner.count_on(reported)
            resumed.resume(replace(g, goal=previous), 1.2)
            restored = previous is not None and previous.place_frame is None
            assert (resumed.planner.goal is not None) == restored
            next_goal = resumed.planner.go_to([1., 0.], place_frame="office")
            assert next_goal.id > max(reported, previous.id if previous else 0)


def test_corrected_place_does_not_reuse_an_old_route_short_of_the_goal():
    m = office()
    s, nav = m.map, LocalNavigator(m.map.cfg.navigator)
    direct = update(m, nav, room(), 1.).global_path
    np.testing.assert_allclose(direct[-1], [2., 0.])
    # Larger than the arrival tolerance, smaller than the route-switch tolerance.
    s.planner.follow(lambda _: make(t=[.42, 0., 0.]))
    corrected = update(m, nav, room(), 2.).global_path
    np.testing.assert_allclose(corrected[-1], [2.42, 0.])
    s.packet.T_odom_imu = make(t=[2., 0., 0.])
    assert update(m, nav, room(), 3.).command[0] > 0
    s.packet.T_odom_imu = make(t=[2.42, 0., 0.])
    assert update(m, nav, room(), 4.).mode == Mode.ARRIVED


def test_named_status_waits_for_silent_mapping_and_resumes_with_fresh_guidance():
    m = office()
    s, nav = m.map, LocalNavigator(m.map.cfg.navigator)
    assert update(m, nav, room(), 1.).mode == Mode.GOTO
    now = 1.1 + nav.cfg.guidance_timeout
    out = nav.step(now, room(), s.packet.T_odom_imu, np.zeros(3), .15)
    assert out.mode == nav.mode == Mode.WAITING and not out.command.any()
    resumed = update(m, nav, room(), now + .1)
    assert resumed.mode == nav.mode == Mode.GOTO and resumed.command[0] > 0


def test_status_reports_yaw_and_an_opt_in_named_path():
    m = office()
    m.map.packet.T_imu_body = make(rot("z", .7))
    update(m, LocalNavigator(m.map.cfg.navigator), room(.6), 1.)
    m._request({"do": "status"})
    assert m.answer["yaw"] == pytest.approx(.7) and "named_path" not in m.answer
    m._request({"do": "status", "with_path": True})
    path = m.answer["named_path"]
    assert m.answer["named_goal"] == "饮水机" and path == m.map.planner.path.round(3).tolist()
    assert path[0] == [-2, 0] and path[-1] == [2, 0] and np.abs(np.array(path)[:, 1]).max() >= .6
    assert len(json.dumps(m.answer).encode()) < 65536
    m.map.planner.cancel()
    m._request({"do": "status", "with_path": True})
    assert m.answer["named_goal"] == "" and m.answer["named_path"] == []
