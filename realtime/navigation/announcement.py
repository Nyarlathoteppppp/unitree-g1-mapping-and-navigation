"""Announce the first map match without loading the voice SDK into navigation."""
import os
from pathlib import Path
import subprocess
import sys
import threading


def _speak(iface: str, domain: int) -> int:
    # Only the short-lived child creates a DDS participant and an audio client.
    from unitree_sdk2py.core import channel

    # A system service can own the SDK's fixed trace file. Avoid touching it
    # or changing system permissions in this short-lived speaker process.
    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace("/tmp/cdds.LOG", os.devnull)
    channel.ChannelFactoryInitialize(domain, iface)
    from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

    audio = AudioClient()
    audio.SetTimeout(5.0)
    audio.Init()
    return audio.TtsMaker("加载完成", 0)


class ReadyAnnouncement:
    """One instance per on-board session, shared across matches and page requests."""

    def __init__(self, iface: str, domain: int):
        self._iface = iface
        self._domain = domain
        self._lock = threading.Lock()
        self._message = ""

    @property
    def message(self) -> str:
        with self._lock:
            return self._message

    def matched(self) -> None:
        with self._lock:
            if self._message:
                return
            self._message = "「加载完成」播报请求中"
        try:
            threading.Thread(target=self._run, name="g1-ready-voice", daemon=True).start()
        except RuntimeError:
            with self._lock:
                self._message = "播报线程启动失败"

    def _run(self) -> None:
        python = os.environ.get("G1_DDS_PYTHON") or sys.executable
        try:
            result = subprocess.run(
                [python, "-B", "-X", "utf8", str(Path(__file__).resolve()), self._iface, str(self._domain)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=10.0,
            )
            message = "「加载完成」播报已提交" if result.returncode == 0 else "「加载完成」播报失败"
        except subprocess.TimeoutExpired:
            message = "播报请求超时，结果未知"
        except OSError:
            message = "播报进程启动失败"
        with self._lock:
            self._message = message


if __name__ == "__main__":
    sys.exit(0 if _speak(sys.argv[1], int(sys.argv[2])) == 0 else 1)
