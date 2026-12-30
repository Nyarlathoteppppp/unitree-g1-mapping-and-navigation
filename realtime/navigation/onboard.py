"""Run the MID-360 subscriber and the read-only waypoint page on the same computer."""
from contextlib import ExitStack, redirect_stderr
import os
from pathlib import Path
import signal
import subprocess
import sys

from realtime.navigation.locate import Locator, packets, serve_feed


def onboard(args):
    site = Locator(args.source, args.places, args.imu_delay, False)
    site.info["onboard"] = True
    if args.announce:
        from realtime.navigation.announcement import ReadyAnnouncement

        site.announcement = ReadyAnnouncement(args.iface, args.domain)
    args.output.mkdir(parents=True, exist_ok=True)
    recording = args.output / "MID360" if args.record else None
    diagnostic = args.output / "diagnostics.log"
    subscriber = Path(__file__).resolve().parents[1] / "g1_adapter" / "lidar_stream.py"
    # The standalone subscriber may require a different Python with the robot's DDS bindings.
    cmd = [os.environ.get("G1_DDS_PYTHON") or sys.executable, "-uB", str(subscriber),
           "--iface", args.iface, "--domain", str(args.domain)]
    stopping = None
    reader = None

    def request_stop(signum, _frame):
        # A PTY hangup or Ctrl+C must not interrupt a ROS 2 bag commit.
        nonlocal stopping
        stopping = signum
        if reader is not None:
            # Close even if DDS is still initializing and cannot produce a heartbeat.
            reader.terminate()

    with ExitStack() as stack:
        log = stack.enter_context((args.output / "定位.jsonl").open("x", encoding="utf-8"))
        err = stack.enter_context(diagnostic.open("x", encoding="utf-8"))
        stack.enter_context(redirect_stderr(err))
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            stack.callback(signal.signal, sig, signal.signal(sig, request_stop))
        reader = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=err, start_new_session=True)
        try:
            if stopping is not None:
                reader.terminate()
            source = packets(reader.stdout, stopping=lambda: stopping is not None)
            interrupted = serve_feed(site, source, args.port, recording, log, keep_open=False)
        finally:
            process, reader = reader, None
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
            process.wait()
    if not interrupted:
        raise ValueError(f"{site.ended} · 请查看 {diagnostic}")
    if stopping != signal.SIGHUP:
        print(f"定位已结束 · 点云 {site.scans} 帧 · IMU {site.imu} 条 · {args.output}", flush=True)
        if recording is not None:
            print(f"已关闭录包 · {recording}" if (recording / "metadata.yaml").is_file()
                  else "未收到传感器数据，没有录包", flush=True)
