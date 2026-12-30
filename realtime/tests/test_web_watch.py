"""A scripted guard clock, real safety state machine and motion gate. No DDS or shared memory."""
from types import SimpleNamespace

import numpy as np
import pytest

from realtime.config import g1
from realtime.g1_adapter.motion import MotionGate, Permit
from realtime.navigation.navigator import Mode, NavOutput
from realtime.runtime import contract, processes
from realtime.runtime.messages import Guidance

from .test_obstacle_replan import office
from .test_safety_and_planner import active, healthy

WATCH = {"do": "watch", "page": "A"}
STATUS = {"do": "status", "page": "A"}
OTHER = {"do": "status", "page": "B"}
ARM = {"do": "arm"}


@pytest.fixture
def tick(monkeypatch):
    def local(*args, **kw):
        return SimpleNamespace(channel=None, write=lambda *a, **k: None)

    monkeypatch.setattr(processes, "Inbox", local)
    monkeypatch.setattr(processes, "Link", local)
    monkeypatch.setattr(contract, "slot", local)
    monkeypatch.setattr(contract, "ring", local)
    c = processes.Control(g1.core_config())
    c.front.safety = active()
    c.threads.stop.wait = lambda _: c.threads.stop.set()
    gate = MotionGate(Permit(True, True, "test"))
    for t in (1., 1.1):
        gate.evaluate(t, np.zeros(3), dict(t=t, state="ready"), contract.RobotState(t=t, fsm_id=500, remote_t=t))

    def cycle(t, *requests, adapter=None, lidar_age=.05, takeover=False):
        monkeypatch.setattr(processes, "time", SimpleNamespace(monotonic=lambda: t))
        c.robot_state = contract.RobotState(t=t, fsm_id=500, remote_t=t, remote_active=takeover)
        info = dict(t=t, permitted=True, shadow=False, reasons=[])
        info.update(adapter or {})
        c.adapter.read = lambda: (info, None)
        c.front.guard = lambda now, **kw: c.front.safety.step(healthy(now, (.15, 0, 0), lidar_age=lidar_age, **kw))
        c.command.write = lambda cmd, **h: setattr(cycle, "output", gate.evaluate(t, cmd, h, c.robot_state))
        c.inbox.poll = lambda: requests
        replies = {}
        c.inbox.reply = lambda q, a: replies.update({id(q): a})
        c.threads.stop.clear()
        c._guard()
        return [replies[id(q)] for q in requests]

    cycle.control = c
    return cycle


def test_only_committed_mode_and_id_are_visible_to_other_threads(tick):
    control = tick.control
    front = control.front
    for previous, goal_id, mode in [(0, 31, Mode.ARRIVED), (31, 32, Mode.GOTO), (32, 0, Mode.IDLE)]:
        front.nav.goal = SimpleNamespace(id=goal_id) if goal_id else None
        assert control.status()["goal_id"] == front.report(1.).goal_id == previous
        front.nav.mode = mode
        front.commit(NavOutput(np.zeros(3), mode), 1.)
        status, report = control.status(), front.report(1.)
        assert status["goal_id"] == report.goal_id == goal_id
        assert status["mode"] == report.mode == mode.value


def test_page_lost_without_requests_and_reconnecting_requires_manual_arm(tick):
    assert tick(2., WATCH)[0]["ok"] and tick.output.velocity[0] > 0
    tick(3.21)
    assert not tick.output.live and not tick.output.velocity.any()
    status, watch = tick(4., STATUS, WATCH)
    assert status["watch_timeout"] and status["safety"] == "ready" and not watch["ok"]
    assert not tick.output.live
    armed, status = tick(4.1, ARM, OTHER)
    assert armed["armed"] and not status["watch_timeout"] and not status["other_page"]
    assert tick(4.2, dict(WATCH, page="B"))[0]["ok"]


def test_only_owner_status_renews_and_expiry_precedes_late_messages(tick):
    assert tick(2., WATCH)[0]["ok"]
    assert not tick(3., STATUS)[0]["other_page"]
    other, rejected, same = tick(3.3, OTHER, dict(WATCH, page="B"), WATCH)
    assert other["other_page"] and not rejected["ok"] and same["ok"]
    cli, = tick(4., {"do": "status"})
    assert cli["safety"] == "active" and "other_page" not in cli
    status, watch, arm = tick(4.21, STATUS, WATCH, ARM)
    assert status["watch_timeout"] and not watch["ok"] and not arm["armed"]
    assert not tick.output.live


@pytest.mark.parametrize("stop", ["disarm", "stop"])
def test_stop_wins_over_racing_arm_and_releases_owner(tick, stop):
    tick(2., WATCH)
    stopped, arm, status = tick(2.1, {"do": stop}, ARM, OTHER)
    assert stopped["ok"] and not arm["armed"] and not tick.output.live
    assert not status["other_page"] and not status["watch_timeout"]


def test_hold_keeps_owner_but_manual_takeover_clears_it(tick):
    tick(2., WATCH)
    status, = tick(2.1, OTHER, lidar_age=1.)
    assert status["safety"] == "hold" and status["other_page"]
    status, = tick(2.2, OTHER, takeover=True)
    assert status["safety"] == "latched" and not status["other_page"]


def test_lost_page_during_hold_cannot_resume_with_the_lidar(tick):
    tick(2., WATCH)
    tick(2.1, lidar_age=1.)
    tick(3.21, lidar_age=1.)
    arm, status = tick(3.25, ARM, OTHER)
    assert not arm["armed"] and status["watch_timeout"] and not status["other_page"]
    status, = tick(4., STATUS)
    assert status["safety"] == "ready" and status["watch_timeout"] and not tick.output.live


def test_stop_racing_the_first_watch_cannot_be_undone_in_the_same_cycle(tick):
    stopped, arm, watch = tick(2., {"do": "disarm"}, ARM, WATCH)
    assert stopped["ok"] and not arm["armed"] and not watch["ok"] and not tick.output.live


def test_no_watch_has_no_timeout_and_bad_adapter_or_page_cannot_bind(tick):
    for page in (None, "", " ", 1):
        assert not tick(2., dict(WATCH, page=page))[0]["ok"]
    for adapter in (dict(shadow=True), dict(permitted=False), dict(reasons=["rpc_failing"])):
        assert not tick(2.1, WATCH, adapter=adapter)[0]["ok"]
    denied, status = tick(2.5, WATCH, STATUS, adapter=dict(t=2.29))
    assert not denied["ok"] and not status["adapter_fresh"] and status["adapter_age_s"] == .21
    status, = tick(8., {"do": "status"})
    assert status["safety"] == "active" and status["adapter_fresh"] and not status["watch_timeout"]


def test_has_goal_includes_ordinary_coordinates_without_exposing_a_named_path():
    m = office()
    query = dict(do="status", with_path=True)
    m._request(query)
    assert m.answer["has_goal"] and m.answer["named_goal"]
    m.map.planner.go_to([1., 0.])
    m._request(query)
    assert m.answer["has_goal"] and not m.answer["named_goal"] and not m.answer["named_path"]
    m.map.planner.cancel()
    m._request(query)
    assert not m.answer["has_goal"]


def test_has_goal_includes_a_resumable_task_before_first_packet():
    m = office()
    m._left = Guidance(1., np.eye(4), m.map.planner.go_to([1., 0.]))
    m.map.packet = None
    m.map.planner.cancel()
    m._request(dict(do="status", with_path=True))
    assert m.answer["has_goal"] and not m.answer["named_goal"]
    m.guidance = SimpleNamespace(write=lambda b: None)
    m._request(dict(do="cancel"))
    assert m.answer["ok"]
    m._request(dict(do="status", with_path=True))
    assert not m.answer["has_goal"]
