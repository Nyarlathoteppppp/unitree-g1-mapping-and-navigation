"""Named targets. The CLI and the mapping handler are tested without sockets or a running robot."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from realtime.config import g1
from realtime.navigation.places import resolve_place
from realtime.runtime import app
from realtime.runtime.map_server import MapServer
from realtime.runtime.processes import Mapping


@pytest.fixture
def places(tmp_path):
    path = tmp_path / "places.json"
    path.write_text(json.dumps({"frame": "office", "places": {
        "饮水机": {"x": 1.2, "y": -2, "yaw": 0.0, "aliases": ["去饮水机", "取水"]},
        "门口": {"x": 3, "y": 0, "aliases": ["取水"]},
    }}, ensure_ascii=False), encoding="utf-8")
    return path


def test_name_and_alias_resolve_to_same_standing_pose(places):
    request = resolve_place(places, "饮水机")
    assert request == {"do": "goto", "frame": "office", "x": 1.2, "y": -2.0, "yaw": 0.0, "label": "饮水机"}
    assert resolve_place(places, "去饮水机") == request
    assert resolve_place(places, "门口")["yaw"] is None


@pytest.mark.parametrize("text,error", [
    ('{"frame":"office","places":{"A":{"x":1,"y":2},"A":{"x":3,"y":4}}}', "duplicate"),
    ('{"places":{"A":{"x":1,"y":2}}}', "frame"),
    ('{"frame":"office","places":{"A":{"x":1,"y":2,"yaw":NaN}}}', "finite"),
    ('{"frame":"office","places":{"A":{"x":true,"y":2}}}', "finite"),
    ('{"frame":"office","places":{"A":{"x":1,"y":2,"aliases":"ABC"}}}', "aliases"),
])
def test_invalid_table(places, text, error):
    places.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        resolve_place(places, "A")


def test_preview_and_rejected_names_never_contact_mapping(places, monkeypatch, capsys):
    monkeypatch.setattr(app, "ask", lambda *a, **kw: pytest.fail("unexpected request"))
    cmd = ["goto-place", str(places)]
    assert app.main([*cmd, "去饮水机"]) == 0
    assert json.loads(capsys.readouterr().out) == {"preview": True, "request": resolve_place(places, "饮水机")}
    for name, error in [("饮水", "unknown"), ("取水", "ambiguous")]:
        assert app.main([*cmd, name, "--send"]) == 1
        assert error in capsys.readouterr().err
    for flag in ("--here", "--s"):
        with pytest.raises(SystemExit):
            app.main([*cmd, "饮水机", flag])


def test_send_checks_control_and_forwards_current_order(places, monkeypatch):
    sent = []
    control = {"safety": "active", "adapter": {"shadow": True, "permitted": False}}

    def ask(target, request, timeout=2.0, prefix=None):
        assert prefix == "sim_"
        if request["do"] == "status":
            return control if target == "control" else {"revision": "first"}
        sent.append((target, request))
        return {"ok": True, "goal": 1}

    monkeypatch.setattr(app, "ask", ask)
    args = ["goto-place", str(places), "去饮水机", "--prefix", "sim_", "--send"]
    assert app.main(args) == 1 and not sent
    control["adapter"].update(shadow=False, permitted=True)
    assert app.main(args) == 0
    assert sent == [("mapping", dict(resolve_place(places, "饮水机"), revision="first"))]


def test_mapping_checks_current_frame_before_replacing_goal(places):
    m = Mapping.__new__(Mapping)  # no channels
    m.map = s = MapServer(g1.core_config())
    answers = []
    m.inbox = SimpleNamespace(reply=lambda q, a: answers.append(a))
    s.frame = s.home = "office"
    goto = resolve_place(places, "饮水机")
    m._request(goto)
    assert not answers.pop()["ok"] and s.planner.goal is None
    s.packet = SimpleNamespace(T_odom_imu=np.eye(4), T_imu_body=np.eye(4), t=2.0, trusted=True)
    m._request({**goto, "until": -1}, now=2.05)
    assert "expired" in answers.pop()["error"] and s.planner.goal is None
    m._request(goto, now=2.05)
    first = s.planner.goal
    assert answers.pop()["ok"] and first.label == "饮水机" and first.yaw == 0
    m._request(goto, now=2.0 + s.cfg.safety.lidar_timeout + .01)
    assert "stale" in answers.pop()["error"] and s.planner.goal is first
    s.packet.trusted = False
    m._request(goto, now=2.05)
    assert "untrusted" in answers.pop()["error"] and s.planner.goal is first
    s.packet.trusted = True
    s.frame = s.home = "other"
    m._request(goto)
    assert "frame" in answers.pop()["error"] and s.planner.goal is first
    s.frame = s.home = "office"
    m._request({**goto, "here": True})
    assert not answers.pop()["ok"] and s.planner.goal is first
    s.stored = [SimpleNamespace(frame="office")]
    m._request(goto)
    assert "localised" in answers.pop()["error"] and s.planner.goal is first
    ordinary = {"do": "goto", "x": 1.0, "y": 0.0}
    m._request(ordinary)
    assert not answers.pop()["ok"] and s.planner.goal is first
    m._request({**ordinary, "here": True})
    assert answers.pop()["ok"] and s.planner.goal is not first
