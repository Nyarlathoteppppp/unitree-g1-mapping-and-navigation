"""Read-only localization over a MID-360 CDR pipe or its ROS 2 recording, with no control processes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import copy
import json
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

from realtime.config import g1
from realtime.g1_adapter.dds_source import HostClock
from realtime.g1_adapter.messages import decode_cloud, decode_imu
from realtime.geometry import yaw_of
from realtime.mapping.global_grid import DROP, FREE, OBSTACLE
from realtime.navigation.station import Station, make_server
from realtime.runtime.core import RealtimeCore
from realtime.sensors.types import LidarScan


TOPICS = {b"C": ("/utlidar/cloud_livox_mid360", "sensor_msgs/msg/PointCloud2"),
          b"I": ("/utlidar/imu_livox_mid360", "sensor_msgs/msg/Imu")}


def packets(stream, *, stopping=None):
    """Input from g1_adapter/lidar_stream.py over SSH without a PTY."""
    while True:
        head = stream.read(5)
        if stopping is not None and stopping():
            # An operator stop also closes the local DDS subscriber's pipe.
            raise KeyboardInterrupt
        if not head:
            return
        if len(head) != 5:
            raise ValueError("传感器数据头不完整")
        kind, size = struct.unpack("<cI", head)
        if kind == b"H" and not size:
            continue
        if kind not in TOPICS:
            raise ValueError("SSH 输出中混有文本，请用非交互式终端传输二进制数据")
        raw = stream.read(size)
        if len(raw) != size:
            if stopping is not None and stopping():
                raise KeyboardInterrupt
            raise ValueError("传感器数据中断，最后一条消息不完整")
        yield kind, raw


def capture(source, path: Path):
    """Record raw input on this host. Preserve CDR including sensor stamps even if localization fails."""
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS2_HUMBLE)
    writer = None
    try:
        for kind, raw in source:
            # Readers sort by bag time. Anchor it once so that clock corrections
            # on the receiving host cannot reorder clouds or IMU samples.
            received = time.monotonic_ns()
            if writer is None:
                epoch_offset = time.time_ns() - received
                bag = Writer(path, version=8)
                bag.open()
                writer = bag
                links = {k: bag.add_connection(name, msg, typestore=store) for k, (name, msg) in TOPICS.items()}
                print(f"本机开始保存原始点云与 IMU · {path}", file=sys.stderr, flush=True)
            writer.write(links[kind], epoch_offset + received, raw)
            yield kind, raw
    finally:
        if writer is not None:
            # Writer.__exit__ aborts on exceptions, including Ctrl+C. Finish the
            # recording explicitly so the operator can replay the complete messages.
            writer.close()
            print(f"已关闭本机录包 · {path}", file=sys.stderr, flush=True)
        else:
            print("未保存任何传感器消息", file=sys.stderr, flush=True)


def recorded(path: Path, offset: float):
    """Same CDR decoder and pose display as the SSH pipe, paced by receive times, never published to ROS."""
    from rosbags.highlevel import AnyReader

    topics = {topic: k for k, (topic, _) in TOPICS.items()}
    with AnyReader([path]) as bag:
        selected = [c for c in bag.connections if c.topic in topics]
        if not bag.is2 or set(topics) != {c.topic for c in selected}:
            raise ValueError("录包需含原厂 ROS 2 MID-360 点云和 IMU 两个话题")
        start = bag.start_time + round(offset * 1e9)
        begin = time.monotonic()
        for c, stamp, raw in bag.messages(selected, start=start):
            delay = (stamp - start) * 1e-9 - (time.monotonic() - begin)
            if delay > 0:
                time.sleep(delay)
            yield topics[c.topic], raw


class Locator(Station):
    """One input loop owns the core. HTTP threads only use immutable snapshots and the saved grid."""

    def __init__(self, source: Path, places: Path, imu_delay: float, playback: bool):
        super().__init__(source, places, None, observe=True)
        self.info.update(playback=playback, tracking=True)
        self.core = RealtimeCore(g1.core_config(imu_delay=imu_delay), stored=str(source))
        self.scans = self.imu = self.dropped = 0
        self.result = None
        self.ended = ""
        self.clock = HostClock()
        self._rate_start = None
        self._rates = None
        self._until = self._background = -np.inf
        self._pending = None

    def ingest(self, kind, raw):
        now = time.monotonic()
        if self._rate_start is None:
            self._rate_start = now, self.scans, self.imu
        begin, nc, ni = self._rate_start
        if now - begin >= 1.0:
            self._rates = now, (self.scans - nc) / (now - begin), (self.imu - ni) / (now - begin)
            self._rate_start = now, self.scans, self.imu
        if kind == b"I":
            t, data, _ = decode_imu(raw)
            self.imu += 1
            self.clock.update(t, now)
            self.core.on_imu(np.r_[t, data][None])
            self._until = t - self.core.cfg.imu_delay
        else:
            s = decode_cloud(raw)
            self.scans += 1
            # A driver without IMU must not queue clouds indefinitely. Keep the most recent scan.
            if self._pending is not None:
                self.dropped += 1
            self._pending = LidarScan(s.t0, s.t_end, s.xyz, s.rel_time)
        if self._pending is None or self._until < self._pending.t_end:
            return
        out = self.core.on_scan(self._pending)
        self._pending = None
        if out is None or out.local is None:
            self.result = None
            return
        if out.t - self._background > 0.5:
            self._background = out.t
            self.core.background(out.t)
        m = self.core.map
        store = next((s for s in m.stored if s.frame == self.frame), None)
        pose = None
        if m.joined and m.frame == self.frame:
            T = self.core.body_pose_map() if m.packet is not None and m.packet.trusted else None
            if T is not None:
                pose = [*T[:2, 3].tolist(), float(yaw_of(T))]
            detail = "已匹配底图" if pose else "定位未通过检查"
        elif store is None:
            detail = "坐标系不匹配"
        else:
            detail = f"匹配 {store.searches} 次 · 拒绝 {store.refused} 次"
        # The solve may take longer than the freshness window. Date the result from
        # the sensor clock shared with the IMU, never the time the solve returned.
        # ScanPacket.local is an immutable LocalView. Keep that frame and its transform
        # together. Rasterization belongs to the HTTP request, never the sensor thread.
        self.result = self.clock.to_host(out.t), pose, detail, m.packet, m.backend.T_map_odom.copy()

    def status(self):
        return self._status(self.result)

    def web_status(self, preview=None):
        """Replan against the same snapshot as the displayed changes, off the sensor thread."""
        result = self.result
        status = dict(self._status(result), frame=self.frame)
        if not status["ready"]:
            return status
        state, esdf, origin = self._snapshot(result)
        # snapshot may extend the unknown rim. Register to the original grid in whole cells.
        x, y = np.rint((self.origin - origin) / self.cell).astype(int)
        h, w = self.state.shape
        now = state[y:y+h, x:x+w]
        changed = now != self.state
        cells = {name: np.flatnonzero(changed & (now == value)).tolist()
                 for name, value in (("free", FREE), ("obstacle", OBSTACLE), ("drop", DROP))}
        plan = {}
        if preview is not None:
            q = self.names.get(preview)
            if q is None:
                plan["blocked"] = "未找到该地点，请选择已有点位"
            else:
                try:
                    plan["preview"] = self.preview_route(q, status["pose"][:2], state, esdf, origin)
                except ValueError as e:
                    plan["blocked"] = str(e)
        status = dict(self._status(result), frame=self.frame)
        if status["ready"]:
            status["changes"] = dict(origin=self.origin.tolist(), width=w, **cells)
            status.update(plan)
        return status

    def preview(self):
        result = self.result
        status = self._status(result)
        if not status["ready"]:
            raise ValueError(status["mode"])
        return status["pose"][:2], *self._snapshot(result)

    def _snapshot(self, result):
        packet, transform = result[3:]
        # snapshot may grow the grid's rim. Keep the saved grid and concurrent requests independent.
        grid = copy(self.grid)
        patch = grid.make_patch(-1, packet.local, packet.T_odom_imu, compress=False)
        return grid.snapshot(patch, transform)

    def _status(self, result):
        detail = [f"雷达 {self.scans} 帧", f"IMU {self.imu} 条"]
        rates = self._rates
        if rates is not None and not self.ended and time.monotonic() - rates[0] < 2.0:
            detail.append(f"接收 {rates[1]:.1f} / {rates[2]:.0f} Hz")
        if self.info.get("recording") and not self.ended and (self.scans or self.imu):
            detail.append("正在机身录包" if self.info.get("onboard") else "正在本机录包")
        if self.dropped:
            detail.append(f"等待 IMU 时跳过 {self.dropped} 帧")
        pose, mode = None, "等待点云和 IMU"
        if self.ended:
            mode = self.ended
        elif result is not None and result[0] is not None:
            received, candidate, reason = result[:3]
            age = time.monotonic() - received
            detail += [reason, f"估计帧龄 {age * 1000:.0f} ms"]
            if not self.clock.plausible(received, time.monotonic()) or age > self.core.cfg.safety.lidar_timeout:
                mode = "定位更新中断"
            elif candidate is None:
                mode = "等待匹配底图"
            else:
                pose, mode = candidate, "回放已定位" if self.info["playback"] else "已定位 · 只读"
                detail.append(f"({pose[0]:.2f}, {pose[1]:.2f}) m")
        voice = self.announce(pose is not None) if self.info.get("onboard") and not self.info["playback"] else ""
        return dict(ready=pose is not None, pose=pose, mode=mode, message=" · ".join(detail), voice=voice,
                    scans=self.scans, imu=self.imu, dropped=self.dropped)

    def run(self, source, log):
        last, ready = -np.inf, False
        try:
            for kind, raw in source:
                self.ingest(kind, raw)
                now = time.monotonic()
                if kind != b"C" and now - last < 1.0:
                    continue
                s = self.status()
                if now - last >= 1.0 or s["ready"] != ready:
                    last, ready = now, s["ready"]
                    print(json.dumps(dict(time=time.time(), **s), ensure_ascii=False), file=log, flush=True)
            self.ended = "历史回放已结束" if self.info["playback"] else "传感器连接已断开"
        except KeyboardInterrupt:
            self.ended = "用户已退出定位"
            raise
        except Exception as e:
            self.ended = f"定位读取失败 · {e}"
        finally:
            print(json.dumps(dict(time=time.time(), **self.status()), ensure_ascii=False), file=log, flush=True)
            print(self.ended, file=sys.stderr, flush=True)


def locate(args):
    site = Locator(args.source, args.places, args.imu_delay, args.bag is not None)
    source = recorded(args.bag, args.offset) if args.bag else packets(sys.stdin.buffer)
    serve_feed(site, source, args.port, args.record_bag, sys.stdout, keep_open=True)


def serve_feed(site, source, port, record_bag, log, *, keep_open):
    """Serve until the stream ends or the operator stops it. Return True on an operator stop."""
    if record_bag is not None:
        if record_bag.exists():
            raise FileExistsError(f"录包目录已存在 · {record_bag}")
        source = capture(source, record_bag)
        site.info["recording"] = True
    with make_server(site, port) as server, ThreadPoolExecutor(max_workers=1) as pool:
        site.core.map.submit = pool.submit
        header = json.dumps(dict(url=f"http://127.0.0.1:{server.server_port}/", playback=site.info["playback"],
                                 recording=bool(record_bag), frame=site.frame, imu_delay=site.core.cfg.imu_delay))
        web = threading.Thread(target=server.serve_forever, daemon=True)
        web.start()
        try:
            print(header, file=log, flush=True)
            if log is not sys.stdout:
                print(header, flush=True)
            with closing(source):
                site.run(source, log)
            if keep_open:
                web.join()  # keep the end-of-stream or failure message visible until Ctrl+C
        except KeyboardInterrupt:
            return True
        finally:
            server.shutdown()
    return False
