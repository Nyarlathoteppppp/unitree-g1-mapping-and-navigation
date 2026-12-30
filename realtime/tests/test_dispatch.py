"""Browser dispatch protocol. HTTP stays on loopback, IPC and audio are mocked."""
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from realtime.navigation import station
from realtime.navigation.announcement import ReadyAnnouncement
from realtime.runtime import links

from .test_announcement import worker
from .test_station import live_goal, loopback, site


def test_page_on_a_different_localised_map_does_not_renew_the_watch(site):
    page = site.make("dispatch")
    page.ask = Mock(wraps=page.ask)
    m = site.m.map
    m.frame = "different"
    with patch.object(type(m), "joined", False):
        assert page.status("tab")["frame"] == page.frame
    status = page.status("tab")
    assert status["frame"] == "different" and not status["ready"] and status["pose"] is None
    assert page.ask.call_args.args == ("control", {"do": "status"})


def test_lost_watch_with_old_goal_calls_for_cancellation_before_arm(site):
    page = site.make("dispatch")
    page.command("goto", live_goal(page.status()))
    site.control.update(watch_timeout=True, safety="ready")
    status = page.status()
    assert not status["ready"] and status["has_goal"] and "先停止导航" in status["message"]
    assert page.stop_navigation()["ok"]
    assert "旧目标仍在" not in page.status()["message"]


def test_only_same_origin_status_post_renews_page_and_watch_precedes_goal(site):
    page = site.make("dispatch")
    page.ask = Mock(wraps=page.ask)
    with loopback(page) as call:
        tab = {"page": "test-tab"}
        assert call("/api/status", tab, "http://elsewhere")[0] == 403
        assert call("/api/status", {})[0] == 400
        assert call("/api/stop", {"live": True}, "http://elsewhere")[0] == 403
        page.ask.assert_not_called()
        assert call("/api/status")[0] == 200
        code, status = call("/api/status", tab)
        assert code == 200 and status["ready"] and not status["has_goal"]
        goal = live_goal(status)
        assert call("/api/goto", goal)[0] == 200
        messages = [c.args for c in page.ask.call_args_list]
        # GET and the server's own preflight may read state but cannot extend a lease.
        assert [q for target, q in messages if target == "control" and q["do"] == "status"] == [
            {"do": "status"}, {"do": "status", **tab}, {"do": "status"}]
        deadline = status["stamp"] + 1.2
        assert messages[-2] == ("control", dict(do="watch", page_deadline=deadline, **tab))
        target, request = messages[-1]
        assert (target, request["do"], request["revision"], request["page_deadline"]) == (
            "mapping", "goto", goal["revision"], deadline)
        assert call("/api/status", tab)[1]["has_goal"]
        assert call("/api/goto", goal)[0] == 400
        assert site.requests.count(("control", "watch")) == site.requests.count(("mapping", "goto")) == 1


def test_failed_watch_cannot_queue_a_goal(site):
    page = site.make("dispatch")
    ask = page.ask

    def busy(target, request):
        if target == "control" and request["do"] == "watch":
            raise ValueError("已有其他页面控制导航")
        return ask(target, request)

    page.ask = busy
    with pytest.raises(ValueError, match="其他页面"):
        page.command("goto", live_goal(page.status()))
    assert site.m.map.planner.goal is None and ("mapping", "goto") not in site.requests


def test_old_or_incomplete_click_is_rejected_before_ipc(site, monkeypatch):
    page = site.make("dispatch")
    goal = live_goal(page.status())
    monkeypatch.setattr(station, "time", SimpleNamespace(monotonic=lambda: 10.))
    page.ask = Mock()
    for bad in ({"page": ""}, {"page": 1}, {"stamp": 8.7}, {"stamp": 10.1}, {"stamp": True},
                {"stamp": float("nan")}, {"stamp": "10"}):
        with pytest.raises(ValueError, match="过期"):
            page.command("goto", {**goal, "stamp": 10., **bad})
    for key in ("page", "stamp"):
        with pytest.raises(ValueError, match="过期"):
            page.command("goto", {k: v for k, v in dict(goal, stamp=10.).items() if k != key})
    page.ask.assert_not_called()


def test_ipc_budget_is_shared_across_watch_and_goal(monkeypatch):
    page = station.Station.__new__(station.Station)
    page.prefix = "test"
    clock = Mock(side_effect=[4.75, 5.])
    monkeypatch.setattr(station, "time", SimpleNamespace(monotonic=clock))
    ask = Mock(return_value={"ok": True})
    monkeypatch.setattr(links, "ask", ask)
    watch = dict(do="watch", page="test-tab", page_deadline=5.)
    page.ask("control", watch)
    with pytest.raises(ValueError, match="过期"):
        page.ask("mapping", dict(do="goto", page_deadline=5.))
    ask.assert_called_once_with("control", watch, prefix="test", timeout=.25)


@pytest.mark.parametrize("locked,cleared", [(True, True), (True, False), (False, True), (False, False)])
def test_stop_sends_both_requests_in_parallel_and_reports_each_result(site, locked, cleared):
    page = site.make("dispatch")
    page.command("goto", live_goal(page.status()))
    site.control.update(other_page=True, adapter_fresh=False, watch_timeout=True)
    site.m.map.packet.t -= 2.
    ask = page.ask
    calls = []
    both = threading.Barrier(2, timeout=1.)

    def delayed(target, request):
        calls.append((target, request["do"]))
        # Each side must be reached even when the other has not yet replied.
        both.wait()
        if target == "control" and not locked:
            raise TimeoutError()
        if target == "mapping" and not cleared:
            raise ValueError("cancel refused")
        return ask(target, request)

    page.ask = delayed
    with loopback(page) as call:
        code, result = call("/api/stop", {"live": True})
    assert sorted(calls) == [("control", "disarm"), ("mapping", "cancel")]
    assert result["control"] is locked and result["mapping"] is cleared
    assert (site.control["safety"] == "ready") is locked
    assert (site.m.map.planner.goal is None) is cleared
    if locked and cleared:
        assert code == 200 and result["ok"] and "现场确认停稳" in result["message"]
    else:
        assert code == 503 and not result["ok"] and "遥控器" in result["error"]
        assert result["error"] == result["message"]


@pytest.mark.parametrize("mode", ["preview", "observe", "dispatch"])
def test_stop_requires_both_live_server_and_live_request(site, mode):
    with loopback(site.make(mode)) as call:
        for body in ({}, {"live": False}, {"live": 1}):
            assert call("/api/stop", body)[0] == 400
        if mode != "dispatch":
            assert call("/api/stop", {"live": True})[0] == 400
    assert site.requests == []


@pytest.mark.parametrize("mode", ["dispatch", "observe"])
def test_first_valid_map_match_announces_once_even_with_motion_locked(site, worker, mode):
    run, threads = worker
    page = site.make(mode)
    page.announcement = ReadyAnnouncement("lo", 0)
    site.control["safety"] = "ready"
    m = site.m.map
    with patch.object(m, "packet", None):
        assert page.status()["voice"] == ""
    with patch.object(type(m), "joined", False):
        assert page.status()["voice"] == ""
    m.frame = "different"
    assert page.status()["voice"] == ""
    m.frame = page.frame
    m.packet.t -= 2.
    assert page.status()["voice"] == ""
    m.packet.t, m.packet.trusted = time.monotonic(), False
    assert page.status()["voice"] == "" and not threads
    m.packet.trusted = True
    first = page.status()
    assert first["pose"] is not None and "加载完成" in first["voice"]
    threads[0].join(2.)
    m.packet.t -= 2.
    assert page.status()["pose"] is None
    m.packet.t = time.monotonic()
    assert "已提交" in page.status()["voice"]
    assert len(threads) == 1
    run.assert_called_once()
    assert all(do == "status" for _, do in site.requests)
