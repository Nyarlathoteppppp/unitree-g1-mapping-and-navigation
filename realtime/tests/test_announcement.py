"""The worker process and the Unitree SDK are both mocked. Never open DDS."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from realtime.navigation import announcement


@pytest.fixture
def worker(monkeypatch):
    threads = []

    def spawn(**kwargs):
        threads.append(threading.Thread(**kwargs))
        return threads[-1]

    run = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(announcement.subprocess, "run", run)
    monkeypatch.setattr(announcement, "threading", SimpleNamespace(Lock=threading.Lock, Thread=spawn))
    monkeypatch.delenv("G1_DDS_PYTHON", raising=False)
    return run, threads


def test_concurrent_first_match_never_waits_or_repeats(worker, monkeypatch):
    run, threads = worker
    monkeypatch.setenv("G1_DDS_PYTHON", "/mock/sdk/python")
    started, release = threading.Event(), threading.Event()

    def held(*args, **kwargs):
        started.set()
        release.wait(5)
        return SimpleNamespace(returncode=0)

    run.side_effect = held
    voice = announcement.ReadyAnnouncement("eth0", 17)
    assert voice.message == ""
    with ThreadPoolExecutor(max_workers=8) as pool:
        try:
            callers = [pool.submit(voice.matched) for _ in range(32)]
            assert started.wait(2)
            for future in callers:
                future.result(timeout=1)
            assert voice.message == "「加载完成」播报请求中"
            assert len(threads) == 1 and threads[0].daemon
        finally:
            release.set()
    threads[0].join(2)
    assert voice.message == "「加载完成」播报已提交"
    voice.matched()
    run.assert_called_once_with(
        ["/mock/sdk/python", "-B", "-X", "utf8", str(Path(announcement.__file__).resolve()), "eth0", "17"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10.0,
    )


@pytest.mark.parametrize("error,expected", [
    (None, "播报失败"),
    (FileNotFoundError(), "进程启动失败"),
    (subprocess.TimeoutExpired("voice", 10), "超时，结果未知"),
])
def test_failure_does_not_retry_on_relocalization(worker, error, expected):
    run, threads = worker
    run.side_effect = error
    run.return_value = SimpleNamespace(returncode=1)
    voice = announcement.ReadyAnnouncement("enp1s0", 0)
    voice.matched()
    threads[0].join(2)
    assert expected in voice.message
    voice.matched()
    assert run.call_count == len(threads) == 1
    assert run.call_args.args[0][0] == sys.executable


def test_unavailable_thread_does_not_interrupt_matching(worker, monkeypatch):
    run, _ = worker
    thread = Mock()
    thread.return_value.start.side_effect = RuntimeError("cannot start thread")
    monkeypatch.setattr(announcement.threading, "Thread", thread)
    voice = announcement.ReadyAnnouncement("lo", 198)
    voice.matched()
    voice.matched()
    assert voice.message == "播报线程启动失败"
    thread.assert_called_once()
    run.assert_not_called()


def test_missing_sdk_only_fails_the_child(monkeypatch):
    monkeypatch.setitem(sys.modules, "unitree_sdk2py.core", None)
    monkeypatch.setitem(sys.modules, "unitree_sdk2py.core.channel", None)
    monkeypatch.setattr(sys, "argv", [announcement.__file__, "lo", "198"])
    with pytest.raises(ModuleNotFoundError):
        runpy.run_path(announcement.__file__, run_name="__main__")


@pytest.mark.parametrize("code,exit_code", [(0, 0), (1001, 1)])
def test_child_uses_only_local_tts(monkeypatch, code, exit_code):
    calls = Mock()
    calls.ChannelConfigHasInterface = "<OutputFile>/tmp/cdds.LOG</OutputFile>"
    calls.AudioClient.return_value.TtsMaker.return_value = code
    monkeypatch.setitem(sys.modules, "unitree_sdk2py", None)
    monkeypatch.setitem(sys.modules, "unitree_sdk2py.core", SimpleNamespace(channel=calls))
    monkeypatch.setitem(sys.modules, "unitree_sdk2py.core.channel", calls)
    monkeypatch.setitem(sys.modules, "unitree_sdk2py.g1.audio.g1_audio_client", calls)
    monkeypatch.setattr(sys, "argv", [announcement.__file__, "lo", "198"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(announcement.__file__, run_name="__main__")
    assert result.value.code == exit_code
    assert calls.ChannelConfigHasInterface == f"<OutputFile>{announcement.os.devnull}</OutputFile>"
    assert calls.mock_calls == [
        call.ChannelFactoryInitialize(198, "lo"),
        call.AudioClient(),
        call.AudioClient().SetTimeout(5.0),
        call.AudioClient().Init(),
        call.AudioClient().TtsMaker("加载完成", 0),
    ]
