"""The waypoint page over real HTTP loopback. Never opens a DDS or robot connection."""
import json
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from types import SimpleNamespace

import numpy as np
import pytest

from realtime.navigation import station
from realtime.navigation.navigator import LocalNavigator, Mode
from realtime.runtime import app
from realtime.runtime import processes

from .test_obstacle_replan import office, room, update


@pytest.fixture
def site(tmp_path, monkeypatch):
    m = office()
    m.map.planner.cancel()
    m.map.packet.trusted = True
    m.map.packet.t = time.monotonic()
    m._left = None
    m.guidance = SimpleNamespace(write=lambda _b: None)
    places = tmp_path / "goals.json"
    places.write_text(json.dumps({"frame": "office", "places": {
        "终点": {"x": 2., "y": 0., "yaw": .4, "aliases": ["去终点"]},
        "起点": {"x": -2., "y": 0.},
        "工作台": {"x": 1., "y": -1.},
    }}))
    monkeypatch.setattr(station, "read_index", lambda path: {"home": "office"})
    monkeypatch.setattr(station, "load_grid", lambda path: m.map.grid)
    requests = []
    control = dict(mode="idle", safety="active", reasons=[], adapter=dict(shadow=False, permitted=True),
                   adapter_fresh=True, other_page=False, watch_timeout=False,
                   fsm_id=500, scan_age_s=.055, max_speed=.25)

    def ask(self, target, request):
        requests.append((target, request["do"]))
        if target == "control":
            if request["do"] == "watch":
                assert request["page"]
                return {"ok": True}
            if request["do"] == "disarm":
                control["safety"] = "ready"
                return {"ok": True}
            assert request["do"] == "status"
            return control
        assert target == "mapping"
        m._request(request)
        assert m.answer["ok"], m.answer
        return m.answer

    monkeypatch.setattr(station.Station, "ask", ask)

    def make(mode):
        return station.Station(tmp_path, places, [-2., 0.] if mode == "preview" else None, observe=mode == "observe")

    return SimpleNamespace(make=make, m=m, requests=requests, control=control, places=places)


def live_goal(status):
    return dict(name="终点", live=True, revision=status["revision"], page="test-tab", stamp=status["stamp"])


@pytest.mark.parametrize("previous", ["arrived", "failed"])
@pytest.mark.parametrize("name", ["工作台", "去终点"])
def test_new_goal_does_not_inherit_terminal_state_even_at_same_place(site, previous, name):
    page = site.make("dispatch")
    assert "去终点" in page.info["aliases"]
    first = page.command("goto", live_goal(page.status()))
    site.control.update(mode=previous, goal_id=first["goal_id"])
    expected = "已到达" if previous == "arrived" else "导航失败"
    assert page.status()["mode"] == expected
    new = page.command("goto", dict(live_goal(page.status()), name=name))
    assert new["goal_id"] > first["goal_id"]
    for lag in (-1, 1):
        site.control["goal_id"] = new["goal_id"] + lag
        status = page.status()
        assert status["name"] == new["name"] and status["goal_id"] == new["goal_id"]
        assert status["mode"] == "正在同步" and "目标容差" not in status["message"]
    site.control["goal_id"] = new["goal_id"]
    assert page.status()["mode"] == expected
    page.command("cancel", {"live": True})
    assert page.status()["goal_id"] == 0 and page.status()["mode"] == "正在同步"
    site.control.update(mode="idle", goal_id=0)
    assert page.status()["mode"] == "待命"


def test_preview_detours_without_touching_map_or_runtime(site):
    page = site.make("preview")
    assert not page.info["live"] and not page.info["observe"]
    assert len(page.info["places"]) == 3
    assert page.info["image"].startswith("data:image/png;base64,")
    # Editing a file while an operator has this page open must not change its targets.
    site.places.write_text("{}")
    original = page.state.copy()
    direct = page.command("goto", {"name": "去终点"})
    assert direct["name"] == "终点" and direct["length"] == pytest.approx(4., abs=.05)
    detour = page.command("goto", {"name": "终点", "obstacle": [0., 0.]})
    assert detour["length"] > direct["length"]
    assert np.linalg.norm(detour["path"], axis=1).min() > .64
    with pytest.raises(ValueError, match="无法到达"):
        page.command("goto", {"name": "终点", "obstacle": [2., 0.]})
    assert page.command("goto", {"name": "终点"}) == direct
    np.testing.assert_array_equal(page.state, original)
    page.command("cancel", {})
    assert site.requests == []


@pytest.mark.parametrize("mode", ["observe", "dispatch"])
def test_display_controller_settings_even_if_not_the_rehearsal_values(site, mode):
    page = site.make(mode)
    site.control.update(max_speed=.5, imu_delay=.0087)
    status = page.status()
    assert "限速 0.5 m/s" in status["message"] and "IMU 延迟 8.7 ms" in status["message"]


def test_observe_shows_pose_in_802_without_submitting_anything(site):
    page = site.make("observe")
    site.control.update(fsm_id=802, safety="ready", adapter={"shadow": True, "permitted": False})
    assert not page.live and page.observe
    assert "802" in page.status()["message"]
    preview = page.command("goto", {"name": "终点", "start": [9999, 9999]})
    assert preview["path"][0] == [-2., 0.]
    page.command("cancel", {})
    site.m.map.packet.t -= 2.
    assert not page.status()["ready"] and page.status()["pose"] is None
    with pytest.raises(ValueError, match="定位数据"):
        page.command("goto", {"name": "终点"})
    assert {do for _, do in site.requests} == {"status"} and site.m.map.planner.goal is None


@pytest.mark.parametrize("block", ["frame", "shadow", "disarmed", "stale", "untrusted", "preview_tab",
                                   "adapter_fresh", "watch_timeout", "other_page"])
def test_live_blocked_requests_never_set_goals(site, block):
    page = site.make("dispatch")
    goal = live_goal(page.status())
    goal.update(name="去终点", live=block != "preview_tab")
    if block == "frame":
        site.m.map.frame = "other"
    if block == "shadow":
        site.control["adapter"]["shadow"] = True
    if block == "disarmed":
        site.control["safety"] = "ready"
    if block == "stale":
        site.m.map.packet.t -= 1.
    if block == "untrusted":
        site.m.map.packet.trusted = False
    if block in ("adapter_fresh", "watch_timeout", "other_page"):
        site.control[block] = not site.control[block]
    with pytest.raises(ValueError):
        page.command("goto", goal)
    assert site.m.map.planner.goal is None and all(do == "status" for _, do in site.requests)


@contextmanager
def loopback(page):
    with station.make_server(page, 0) as server:
        service = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        service.start()
        try:
            def call(path, payload=None, origin=None):
                host = f"127.0.0.1:{server.server_port}"
                channel = HTTPConnection(host, timeout=2.)
                headers = {"Origin": origin or "http://" + host, "Content-Type": "application/json"}
                channel.request("GET" if payload is None else "POST", path,
                                None if payload is None else json.dumps(payload), headers)
                response = channel.getresponse()
                result = response.status, json.loads(response.read())
                channel.close()
                return result

            yield call
        finally:
            server.shutdown()
            service.join()


def test_loopback_submission_progress_stall_and_cancel(site):
    page = site.make("dispatch")
    m = site.m
    nav = LocalNavigator(m.map.cfg.navigator)
    with loopback(page) as call:
        assert call("/api/map")[1]["live"]
        goal = live_goal(call("/api/status", {"page": "test-tab"})[1])
        goal.update(x=9999, yaw=-9999)
        assert call("/api/goto", goal, "http://another-host")[0] == 403
        assert call("/api/arm", {})[0] == 404
        assert call("/api/goto", dict(goal, name="未知"))[0] == 400
        assert m.map.planner.goal is None
        m.map.packet.t = time.monotonic()
        assert call("/api/goto", goal)[0] == 200
        np.testing.assert_allclose(m.map.planner.goal.position, [2., 0.])
        assert m.map.planner.goal.yaw == .4
        now = time.monotonic()
        out = update(m, nav, room(), now)
        site.control["mode"] = out.mode.value
        state = call("/api/status")[1]
        assert out.command[0] > 0 and state["name"] == "终点" and state["length"] > 3.9
        pause = update(m, nav, room(4.), now + 1.)
        assert pause.mode == Mode.WAITING and not pause.command.any()
        waiting = call("/api/status")[1]
        assert not waiting["path"] and "没有连通路线" in waiting["blocked"]
        assert update(m, nav, room(), now + 2.).command[0] > 0
        assert not call("/api/status")[1]["blocked"]
        site.control["safety"] = "hold"
        assert call("/api/cancel", {"live": True})[0] == 200
        assert m.map.planner.goal is None
        assert not update(m, nav, room(), now + 3.).command.any()
    assert [(t, do) for t, do in site.requests if do != "status"] == [
        ("control", "watch"), ("mapping", "goto"), ("mapping", "cancel")]


def test_measured_imu_delay_reaches_controller(monkeypatch):
    cfgs = []

    class Done(Exception):
        pass

    def control(cfg, *args):
        cfgs.append(cfg)
        raise Done

    monkeypatch.setattr(processes, "Control", control)
    monkeypatch.setattr(app, "_stop_event", lambda: None)
    with pytest.raises(Done):
        app.main(["control", "--imu-delay", "0.004", "--max-speed", "0.25"])
    assert cfgs[0].imu_delay == .004
    assert cfgs[0].navigator.local.max_linear == .25
