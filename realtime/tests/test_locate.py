"""Read-only sensor pipe, local obstacle overlay and stale-position behavior."""
from io import BytesIO, StringIO
import json
import struct
import time
from types import SimpleNamespace

import numpy as np
import pytest

from realtime.g1_adapter import lidar_stream
from realtime.g1_adapter.messages import FACTORY_POINT, encode_cloud, encode_imu
from realtime.navigation import locate

from .test_obstacle_replan import room
from .test_station import site  # reuse the map and fail if the locator accesses a runtime


def test_ssh_packets_only_pass_complete_cdr():
    def msg(tag, raw):
        return struct.pack("<cI", tag, len(raw)) + raw

    stream = msg(b"H", b"") + msg(b"I", b"imu") + msg(b"C", b"cloud")
    assert list(locate.packets(BytesIO(stream))) == [(b"I", b"imu"), (b"C", b"cloud")]
    for data in (stream[:-1], stream[:4], b"SDK startup message"):
        with pytest.raises(ValueError):
            list(locate.packets(BytesIO(data)))


def test_refuse_incompatible_library_before_opening_domain(monkeypatch):
    monkeypatch.setattr(lidar_stream.importlib.metadata, "version", lambda name: "11.0")
    with pytest.raises(SystemExit, match="0.10"):
        lidar_stream.stream(BytesIO(), "lo")


@pytest.mark.parametrize("end", ["end", "keyboard", "closed"])
def test_capture_preserves_the_original_cdr_even_when_stopped(tmp_path, end):
    rows = [(b"I", encode_imu(10., [0, 0, 0], [0, 0, -1])),
            (b"C", encode_cloud(10., np.zeros(4, FACTORY_POINT)))]

    def source():
        yield from rows
        if end == "keyboard":
            raise KeyboardInterrupt

    path = tmp_path / "recording"
    messages = locate.capture(source(), path)
    assert next(messages) == rows[0] and next(messages) == rows[1]
    if end == "closed":
        messages.close()
    else:
        with pytest.raises(KeyboardInterrupt if end == "keyboard" else StopIteration):
            next(messages)
    assert (path / "metadata.yaml").exists()
    assert list(locate.recorded(path, 0)) == rows
    assert not list(locate.capture([], tmp_path / "empty"))
    assert not (tmp_path / "empty").exists()


def test_system_clock_adjustment_does_not_reorder_a_bag(tmp_path, monkeypatch):
    from rosbags.highlevel import AnyReader

    # A wall-clock step in the middle of recording would otherwise make
    # timestamp-ordered readers put the next cloud ahead of the older IMU.
    epoch = 1_700_000_000_000_000_000
    clocks = SimpleNamespace(wall=epoch, ticks=2_000_000_000)
    monkeypatch.setattr(locate, "time", SimpleNamespace(
        time_ns=lambda: clocks.wall, monotonic_ns=lambda: clocks.ticks))
    rows = [(b"I", encode_imu(10., [0, 0, 0], [0, 0, -1])),
            (b"C", encode_cloud(10., np.zeros(4, FACTORY_POINT))),
            (b"I", encode_imu(10.005, [0, 0, 0], [0, 0, -1]))]

    def source():
        for row, adjustment, dt in zip(rows, (0, -544_000_000, 555_000_000), (0, 2_000_000, 5_000_000)):
            clocks.wall = epoch + adjustment + dt
            clocks.ticks = 2_000_000_000 + dt
            yield row

    path = tmp_path / "adjustment"
    assert list(locate.capture(source(), path)) == rows
    with AnyReader([path]) as bag:
        actual = [(stamp - epoch, raw) for _, stamp, raw in bag.messages()]
    assert actual == [(0, rows[0][1]), (2_000_000, rows[1][1]), (5_000_000, rows[2][1])]


@pytest.fixture
def reader(site, monkeypatch):
    fake = SimpleNamespace(cfg=site.m.map.cfg)
    monkeypatch.setattr(locate, "RealtimeCore", lambda *a, **kw: fake)
    page = locate.Locator(site.places.parent, site.places, .005, False)
    assert page.info["playback"] is False and page.info["observe"] and not page.live
    return page


def result(view, age=0.0):
    packet = SimpleNamespace(T_odom_imu=np.eye(4), local=view)
    packet.T_odom_imu[0, 3] = -2.
    return time.monotonic() - age, [-2., 0., 0.], "已匹配底图", packet, np.eye(4)


def test_local_preview_tracks_obstacles_and_never_writes_to_map_or_runtime(site, reader):
    target = {"name": "终点", "start": [2., 0.]}
    with pytest.raises(ValueError, match="等待"):
        reader.command("goto", target)
    saved = reader.grid.state.copy()
    reader.result = result(room())
    direct = reader.command("goto", target)
    assert direct["path"][0] == [-2., 0.]
    reader.result = result(room(.7))
    overlay = reader.web_status()["changes"]
    yy, xx = np.divmod(overlay["obstacle"], overlay["width"])
    points = np.c_[xx + .5, yy + .5] * reader.cell + overlay["origin"]
    assert len(points) and np.max(np.abs(points), axis=0)[0] < .2
    assert points[:, 1].min() < -.6 and points[:, 1].max() > .6
    detour = reader.command("goto", target)
    assert detour["length"] > direct["length"] and "雷达" in detour["message"]
    reader.result = result(room(4.))
    with pytest.raises(ValueError, match="无法到达"):
        reader.command("goto", target)
    reader.result = result(room())
    assert not reader.web_status()["changes"]["obstacle"]
    assert reader.command("goto", target) == direct
    reader.result = result(room(), age=1.25)
    assert not reader.status()["ready"] and reader.status()["pose"] is None
    assert "changes" not in reader.web_status()
    with pytest.raises(ValueError, match="中断"):
        reader.command("goto", target)
    with pytest.raises(ValueError, match="页面"):
        reader.command("goto", dict(target, live=True))
    np.testing.assert_array_equal(reader.grid.state, saved)
    assert site.requests == []


def test_status_replans_and_shares_the_display_snapshot(site, reader, monkeypatch):
    calls = []
    snapshot = reader._snapshot
    monkeypatch.setattr(reader, "_snapshot", lambda r: calls.append(r) or snapshot(r))
    reader.result = result(room())
    direct = reader.web_status(preview="去终点")
    assert direct["preview"]["name"] == "终点" and not direct["changes"]["obstacle"]
    reader.result = result(room(.7))
    detour = reader.web_status(preview="终点")
    assert detour["changes"]["obstacle"] and detour["preview"]["length"] > direct["preview"]["length"]
    reader.result = result(room(4.))
    blocked = reader.web_status(preview="终点")
    assert blocked["ready"] and "无法到达" in blocked["blocked"] and "preview" not in blocked
    reader.result = result(room())
    assert reader.web_status(preview="终点")["preview"] == direct["preview"]
    assert len(calls) == 4
    assert "preview" not in reader.web_status()  # another browser tab has no selection
    assert "未找到" in reader.web_status(preview="不存在")["blocked"]
    reader.result = result(room(), age=1.)
    stale = reader.web_status(preview="终点")
    assert not stale["ready"] and "preview" not in stale and "changes" not in stale
    assert site.requests == []


@pytest.mark.parametrize("stop", ["eof", "error", "interrupt"])
def test_log_ends_without_a_current_position(reader, stop):
    reader.result = result(room())
    assert reader.status()["ready"]
    log = StringIO()

    def source():
        yield from ()
        if stop == "error":
            raise ValueError("incomplete")
        if stop == "interrupt":
            raise KeyboardInterrupt

    if stop == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            reader.run(source(), log)
    else:
        reader.run(source(), log)
    end = json.loads(log.getvalue().splitlines()[-1])
    assert end["mode"] == reader.ended and end["pose"] is None and not end["ready"]
