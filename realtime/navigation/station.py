"""Local waypoint UI. Offline planning never opens a runtime connection."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from realtime import _core
from realtime.mapping.global_grid import DROP, OBSTACLE, UNKNOWN
from realtime.navigation.lidar import BlockedEndpoint, route
from realtime.navigation.nav2_map import load_grid
from realtime.navigation.places import lookup, motion_problem, read_places
from realtime.navigation.route_view import grid_png
from realtime.runtime.map_files import read_index


def with_obstacle(state, origin, cell, xy):
    """Apply one temporary 40 cm radius disc to a copy, in map coordinates."""
    y, x = np.ogrid[:state.shape[0], :state.shape[1]]
    u, v = (np.asarray(xy, float) - origin) / cell - 0.5
    obstacle = (x - u)**2 + (y - v)**2 <= (0.4 / cell)**2
    if not obstacle.any():
        raise ValueError("临时障碍超出地图")
    overlay = state.copy()
    overlay[obstacle] = OBSTACLE
    d = _core.distance_transform((overlay >= OBSTACLE).astype(np.uint8))
    return overlay, np.maximum(0, (d - 0.5) * cell).astype(np.float32)


def public_goal(q):
    return dict(name=q["label"], x=q["x"], y=q["y"], yaw=q["yaw"])


def distance(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) else None


class Station:
    def __init__(self, source: Path, places: Path, start, prefix=None, *, observe=False):
        self.frame = read_index(source)["home"]
        self.start, self.prefix = start, prefix
        self.observe, self.live = observe, start is None and not observe
        # Freeze the file for this page. A displayed target and a submitted target must match.
        saved = read_places(places)
        if saved["frame"] != self.frame:
            raise ValueError("点位文件和地图坐标系不一致")
        table = saved["places"]
        self.names = {}
        for label, pose in table.items():
            for key in [label, *pose.get("aliases", [])]:
                self.names[key] = lookup(saved, key)
        self.grid = grid = load_grid(source)
        self.state, self.esdf, self.origin = grid.snapshot()
        self.cell = grid.cell
        x, y, w, h = cv2.boundingRect(self.state)
        if not w:
            raise ValueError("底图没有可显示的栅格")
        self.info = dict(image="data:image/png;base64," + grid_png(self.state[y:y+h, x:x+w]),
                         origin=(self.origin + np.array([x, y]) * self.cell).tolist(), cell=self.cell,
                         places=[public_goal(self.names[k]) for k in table], start=start, live=self.live, observe=observe, frame=self.frame)

    def ask(self, target, q):
        from realtime.runtime.links import PREFIX, ask

        answer = ask(target, q, prefix=self.prefix or PREFIX)
        if not answer.get("ok"):
            raise ValueError(answer.get("error", "导航服务拒绝请求"))
        return answer

    def status(self):
        if not (self.live or self.observe):
            return dict(ready=True, pose=None, mode="离线预览", message="未连接机器人")
        m = self.ask("mapping", {"do": "status", "with_path": self.live})
        c = self.ask("control", {"do": "status"})
        matched = m["localised"] and m["frame"] == self.frame
        found = matched and m["pose_fresh"] and m["position"] is not None
        pose = [*m["position"][:2], m["yaw"]] if found else None
        fsm = c.get("fsm_id")
        detail = ['FSM ' + (str(fsm) if fsm is not None else '未读到')]
        if c.get("max_speed") is not None:
            detail.append(f'限速 {c["max_speed"]:g} m/s')
        if c.get("imu_delay") is not None:
            detail.append(f'IMU 延迟 {1000 * c["imu_delay"]:g} ms')
        if self.observe:
            detail.extend([f'雷达 {m["scans"]} 帧', c["safety"]])
            if c.get("scan_age_s") is not None:
                detail.append(f'最近帧 {c["scan_age_s"] * 1000:.0f} ms')
            if found:
                detail.append(f'({pose[0]:.2f}, {pose[1]:.2f}) m')
            return dict(ready=found, pose=pose, mode="已定位 · 只读" if found else "定位数据过期或未通过检查" if matched else "等待匹配底图",
                        message=" · ".join(detail), scans=m["scans"])
        msg = motion_problem(c)
        if not found:
            msg = "定位数据过期或未通过检查" if matched else "尚未定位到点位所属的地图"
        path = m.get("named_path", []) if found else []
        mode = {"idle": "待命", "goto": "导航中", "waiting": "等待通行或定位", "arrived": "已到达",
                "failed": "导航失败", "explore": "探索中", "recovery": "恢复中"}.get(c["mode"], c["mode"])
        note = {"waiting": "通路或定位恢复后会自动续走。长时间等待请检查门角与盲区，或取消任务。",
                "goto": "任务执行中 · 更换目标会重新规划", "arrived": "已进入目标容差范围，请核对实际站位"}.get(
                    c["mode"], "已定位，提交后 G1 可能立即移动")
        return dict(ready=not msg, pose=pose, mode=mode if not msg else "暂不可下发",
                    message=" · ".join([*detail, msg or note]),
                    name=m.get("named_goal", "") if found else "",
                    revision=m["revision"], path=path, length=distance(path))

    def web_status(self):
        return self.status()

    def preview(self):
        status = self.status()
        if not status["ready"]:
            raise ValueError(status["mode"])
        return status["pose"][:2], self.state, self.esdf, self.origin

    def command(self, action, data):
        # A preview tab left open across a restart must never issue live commands.
        if not isinstance(data, dict) or data.get("live", False) is not self.live:
            raise ValueError("页面运行模式已改变，请刷新")
        if action == "cancel":
            if self.live:
                self.ask("mapping", {"do": "cancel"})
            return dict(message="已撤销导航目标，需现场确认停稳" if self.live else "已清除预览路线")
        q = self.names.get(data.get("name"))
        if q is None:
            raise ValueError("未找到该地点，请选择已有点位")
        if self.live:
            status = self.status()
            if not status["ready"]:
                raise ValueError(status["message"])
            if status["revision"] != data.get("revision"):
                raise ValueError("导航任务已变更，之前的请求已失效")
            answer = self.ask("mapping", dict(q, revision=status["revision"]))
            return dict(**public_goal(q), path=[], length=None, message=f'已提交目标 #{answer["goal"]}，等待在线规划')
        if self.observe:
            start, state, esdf, origin = self.preview()
        else:
            start = data.get("start", self.start)
            state, esdf, origin = self.state, self.esdf, self.origin
            if data.get("obstacle") is not None:
                state, esdf = with_obstacle(state, origin, self.cell, data["obstacle"])
        return self.preview_route(q, start, state, esdf, origin)

    def preview_route(self, q, start, state, esdf, origin):
        """Plan on the supplied snapshot. This never submits a task to a navigation runtime."""
        try:
            path = route(state, esdf, origin, self.cell, start, [q["x"], q["y"]])
        except BlockedEndpoint as e:
            where = "起点" if e.label == "start" else "终点"
            reason = {DROP: "检测到落差", OBSTACLE: "存在障碍", UNKNOWN: "区域未知"}.get(
                e.cell_state, f"净空 {e.available:.2f} m，小于 {e.required:.2f} m")
            raise ValueError(f"当前无法到达，{where}{reason}。请核对地图和现场。") from e
        except ValueError as e:
            if str(e).startswith("start "):
                if self.observe:
                    raise ValueError("定位点在底图中无法站立，请核对现场与地图") from e
                raise ValueError("起点不可站立，请在白色区域内重新选点或移开障碍") from e
            raise ValueError("当前无法到达，目标或通道被挡。请移开障碍或选择其他点位。") from e
        if self.observe:
            message = "已叠加本帧雷达观测 · 未下发" if state is not self.state else "按点击时的位置和底图预览 · 未下发"
        else:
            message = "已按临时障碍重算路线" if state is not self.state else "已规划 · 未发送运动指令"
        return dict(**public_goal(q), path=path.tolist(), length=distance(path), message=message)


def make_server(station: Station, port: int):
    page = Path(__file__).with_suffix(".html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, data):
            html = isinstance(data, bytes)
            body = data if html else json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.handle_api(False)

        def do_POST(self):
            self.handle_api(True)

        def handle_api(self, post):
            host = self.headers.get("Host")
            # No cross-site form submissions or DNS-rebound hosts on a motion-capable endpoint.
            if host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
                return self.respond(403, dict(error="仅接受本机访问"))
            try:
                if post:
                    if self.headers.get("Origin") != "http://" + host or self.headers.get_content_type() != "application/json":
                        return self.respond(403, dict(error="请使用同源导航页"))
                    if self.path in ("/api/goto", "/api/cancel"):
                        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                        return self.respond(200, station.command(self.path[5:], data))
                    if self.path == "/api/status" and station.info.get("tracking"):
                        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                        return self.respond(200, station.web_status(preview=data["preview"]))
                elif self.path == "/":
                    return self.respond(200, page)
                elif self.path == "/api/map":
                    return self.respond(200, station.info)
                elif self.path == "/api/status":
                    return self.respond(200, station.web_status())
                self.respond(404, dict(error="未知接口"))
            except (ValueError, TypeError, KeyError, IndexError) as e:
                self.respond(400, dict(error=str(e)))
            except OSError:
                self.respond(503, dict(error="导航进程未响应，执行结果未知，请现场核对"))

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(station: Station, port: int):
    with make_server(station, port) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}/", "LIVE" if station.live else "OBSERVE" if station.observe else "PREVIEW", flush=True)
        httpd.serve_forever()
