"""Local read-only page, using a pipe substitute. Never start DDS in the test suite."""
from http.client import HTTPConnection
from io import BytesIO
import json
import signal
import struct
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from realtime.g1_adapter.messages import encode_imu
from realtime.navigation import lidar, locate, onboard

from .test_station import site


@pytest.mark.parametrize("stop,record", [(signal.SIGINT, True), (signal.SIGHUP, True), (signal.SIGTERM, False),
                                         (None, True)])
def test_onboard_session(site, tmp_path, monkeypatch, capsys, stop, record):
    out = tmp_path / "field"
    raw = encode_imu(10., [0., 0., 0.], [0., 0., -1.])
    imu = struct.pack("<cI", b"I", len(raw)) + raw
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM)}
    core = SimpleNamespace(map=SimpleNamespace(), cfg=SimpleNamespace(imu_delay=.005), on_imu=lambda m: None)
    monkeypatch.setattr(locate, "RealtimeCore", lambda *a, **kw: core)
    reader_closed = []

    class Stream(BytesIO):
        def read(self, n):
            if self.tell() == len(imu):
                header = json.loads((out / "定位.jsonl").read_text().splitlines()[0])
                url = urlsplit(header["url"])
                conn = HTTPConnection(url.hostname, url.port, timeout=3)
                try:
                    conn.request("GET", "/api/map")
                    page = json.load(conn.getresponse())
                    assert page["onboard"] and page["observe"] and not page["live"] and not page["playback"]
                    assert page.get("recording", False) == record
                    conn.request("GET", "/api/status")
                    state = json.load(conn.getresponse())
                    assert state["imu"] == 1 and not state["ready"]
                finally:
                    conn.close()
                if stop:
                    signal.getsignal(stop)(stop, None)
            return super().read(n)

    def popen(cmd, **kw):
        assert cmd[0] == "/test/python" and cmd[2].endswith("g1_adapter/lidar_stream.py")
        assert cmd[3:] == ["--iface", "lo", "--domain", "198"]
        assert kw["start_new_session"] and kw["stdin"] == onboard.subprocess.DEVNULL
        wire = Stream(imu + (struct.pack("<cI", b"H", 0) if stop else b""))
        return SimpleNamespace(stdout=wire, poll=lambda: 0 if reader_closed else 2,
                               terminate=lambda: reader_closed.append("terminated"),
                               wait=lambda: reader_closed.append(wire.closed))

    monkeypatch.setattr(onboard.subprocess, "Popen", popen)
    monkeypatch.setenv("G1_DDS_PYTHON", "/test/python")
    argv = ["onboard", str(tmp_path), str(site.places), "--iface", "lo", "--domain", "198",
            "--port", "0", "--output", str(out), "--imu-delay", "0.005"]
    if record:
        argv.append("--record")
    if stop:
        lidar.main(argv)
        assert reader_closed == ["terminated", True]
    else:
        with pytest.raises(SystemExit) as error:
            lidar.main(argv)
        assert error.value.code == 2
        assert "传感器连接已断开" in capsys.readouterr().err
        assert reader_closed == [True]
    assert all(signal.getsignal(s) == old for s, old in previous.items())
    assert not site.requests
    end = json.loads((out / "定位.jsonl").read_text().splitlines()[-1])
    assert not end["ready"] and end["imu"] == 1 and end["scans"] == 0
    if record:
        assert list(locate.recorded(out / "MID360", 0)) == [(b"I", raw)]
    else:
        assert not (out / "MID360").exists()
    # Running the same command twice must not truncate the first session.
    log = (out / "定位.jsonl").read_bytes()
    with pytest.raises(SystemExit):
        lidar.main(argv)
    assert (out / "定位.jsonl").read_bytes() == log
