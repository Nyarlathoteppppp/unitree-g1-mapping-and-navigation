"""Cancellation of a saved destination, with real HTTP loopback and in-memory guidance."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from types import SimpleNamespace

import numpy as np
import pytest

from realtime.navigation import station
from realtime.navigation.navigator import LocalNavigator, Mode
from realtime.runtime.messages import Guidance

from .test_obstacle_replan import office, room, update
from .test_station import live_goal, site


@pytest.fixture
def live_page(site):
    page, m = site.make("dispatch"), site.m
    published = []
    m.guidance = SimpleNamespace(write=lambda b: published.append(Guidance.read(b)))

    def ask(target, q):
        if target == "control":
            return site.control
        assert target == "mapping"
        m.map.packet.t = time.monotonic()
        m._request(q)
        if not m.answer["ok"]:
            raise ValueError(m.answer["error"])
        return m.answer

    page.ask = ask
    return page, m, published


@pytest.mark.parametrize("operation", ["cancel", "stop"])
def test_older_http_request_cannot_start_after_cancel(live_page, operation):
    page, m, _ = live_page
    with station.make_server(page, 0) as server:
        service = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        service.start()
        host = f"127.0.0.1:{server.server_port}"
        headers = {"Origin": "http://" + host, "Content-Type": "application/json"}
        old, stop = HTTPConnection(host, timeout=2.), HTTPConnection(host, timeout=2.)
        try:
            old.request("POST", "/api/status", json.dumps({"page": "test-tab"}), headers)
            goal = live_goal(json.loads(old.getresponse().read()))
            # A delayed final byte lets the second HTTP request run first.
            body = json.dumps(goal).encode()
            old.request("POST", "/api/goto", body[:-1], {**headers, "Content-Length": str(len(body))})
            stop.request("POST", "/api/" + operation, json.dumps({"live": True}), headers)
            reply = stop.getresponse()
            assert reply.status == 200
            reply.read()
            old.send(body[-1:])
            rejected = old.getresponse()
            assert rejected.status in (400, 409)
            assert "任务已变更" in json.loads(rejected.read())["error"]
            assert m.map.planner.goal is None
            # The control stub stays enabled, so only the revision can block the older goal.
            new = live_goal(page.status())
            assert new["revision"] != goal["revision"]
            page.command("goto", new)
            assert m.map.planner.goal.label == "终点"
        finally:
            old.close()
            stop.close()
            server.shutdown()
            service.join()


@pytest.mark.parametrize("operation,phase", [("cancel", "status"), ("stop", "watch")])
def test_cancel_during_control_precheck_invalidates_pending_goal(live_page, operation, phase):
    page, m, _ = live_page
    request = live_goal(page.status())
    ask = page.ask
    checking, finish = threading.Event(), threading.Event()

    def delayed(target, q):
        if target == "control" and q["do"] == phase:
            checking.set()
            assert finish.wait(4.)
        return ask(target, q)

    page.ask = delayed
    with ThreadPoolExecutor(2) as pool:
        old = pool.submit(page.command, "goto", request)
        try:
            assert checking.wait(2.)
            pool.submit(page.command, operation, {"live": True}).result(timeout=2.)
        finally:
            finish.set()
        with pytest.raises(ValueError, match="任务已变更"):
            old.result(timeout=2.)
    assert m.map.planner.goal is None


def test_cancel_ack_cannot_leave_a_resumable_named_goal(live_page):
    page, m, published = live_page
    request = live_goal(page.status())
    old = request["revision"]
    page.command("goto", request)
    published.append(m.map.guidance(time.monotonic()))
    assert published[-1].goal is not None
    at_reply = []
    reply = m.inbox.reply

    def capture(q, answer):
        if q["do"] == "cancel" and answer["ok"]:
            at_reply.append(published[-1])
        reply(q, answer)

    m.inbox.reply = capture
    page.command("cancel", {"live": True})
    assert len(at_reply) == 1 and at_reply[0].goal is None and at_reply[0].path is None
    restarted = office()
    restarted.map.planner.cancel()
    restarted.lat = restarted.map.lat
    restarted._left = at_reply[0]
    assert restarted.map.packet.session == restarted._left.session
    restarted._first_packet(restarted.map.packet)
    assert restarted.map.planner.goal is None
    m._request(dict(do="goto", x=2., y=0., label="终点", frame=m.map.frame, revision=old))
    assert not m.answer["ok"] and m.map.planner.goal is None


def test_no_motion_without_next_background_cycle_after_cancel(live_page):
    page, m, published = live_page
    page.command("goto", live_goal(page.status()))
    nav, view, now = LocalNavigator(m.map.cfg.navigator), room(), time.monotonic()
    assert update(m, nav, view, now).command[0] > 0
    published.append(m.map.guidance(now))
    page.command("cancel", {"live": True})
    # No map.background() here. The local navigator only has the slot written by cancellation.
    nav.accept(published[-1])
    out = nav.step(now + .1, view, m.map.packet.T_odom_imu, np.zeros(3), .15)
    assert out.mode == Mode.IDLE and not out.command.any()
