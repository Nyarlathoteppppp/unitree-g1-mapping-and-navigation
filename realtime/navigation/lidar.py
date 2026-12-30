"""Offline MID-360 + IMU mapping and point-to-point routing on a saved G1 grid."""
from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from realtime import _core
from realtime.benchmarks.long_run import replay
from realtime.config import g1
from realtime.mapping.global_grid import DROP, FREE, OBSTACLE, UNKNOWN
from realtime.navigation.nav2_map import export_nav2, load_grid
from realtime.runtime.core import RealtimeCore
from realtime.sensors.bag import BagReplay


def build(bag_path: Path, output: Path, cloud: str, imu: str, imu_delay: float, rosbag: bool) -> dict:
    """Replay only the two selected sensor topics. No camera, leg, odometry or command input."""
    bag = BagReplay(bag_path, topics={cloud: "scan", imu: "imu"})
    for topic, kind in ((cloud, "scan"), (imu, "imu")):
        if topic not in bag.info or bag.TYPES.get(bag.info[topic][0]) != kind:
            raise ValueError(f"Expected a {kind} topic at {topic}. Available topics: {list(bag.info)}")

    cfg = g1.core_config(imu_delay=imu_delay)
    core = RealtimeCore(cfg)
    # MapServer.save replaces the previous contents of a map library.
    output.mkdir(parents=True, exist_ok=False)
    writer = nullcontext()
    if rosbag:
        from realtime.navigation.nav2_replay import Nav2Replay

        writer = Nav2Replay(output / "replay", T_imu_lidar=cfg.lio.T_imu_lidar)
    scans = registered = exported = 0
    with writer as sink:
        for out, _ in replay(bag, core):
            scans += 1
            if out.local is None or not core.map.packet.trusted:
                continue
            registered += 1
            if sink is not None:
                packet = core.map.packet
                pose = core.body_pose(packet.t)
                if pose is not None:
                    sink.write(packet, core.backend.T_map_odom, pose[0], pose[1])
                    exported += 1

    if not registered:
        raise ValueError("No scans integrated. Check point time fields, IMU overlap and IMU delay.")
    library = output / "maps"
    core.map.save(library)
    # Include the last partially filled keyframe, exactly as later calls to plan will see it.
    grid = load_grid(library)
    state, _, origin = grid.snapshot()
    export_nav2(output, state, origin, grid.cell)
    summary = {
        "cloud_topic": cloud, "imu_topic": imu, "imu_delay_s": imu_delay,
        "input_clouds": bag.info[cloud][1], "input_imu": bag.info[imu][1],
        "processed_scans": scans, "integrated_scans": registered, "replay_scans": exported,
        "resolution_m": grid.cell, "origin_xy_m": origin.tolist(), "shape_yx": list(state.shape),
        "cells": {name: int(np.count_nonzero(state == value)) for name, value in
                  (("unknown", UNKNOWN), ("free", FREE), ("obstacle", OBSTACLE), ("drop", DROP))},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    from realtime.navigation.route_view import write_view

    write_view(output / "map.html", state, origin, grid.cell)
    return summary


class BlockedEndpoint(ValueError):
    """Expose the exact rejected cell to the operator without changing the route."""
    def __init__(self, label, cell_state, available, required):
        super().__init__(f"{label} requires a free cell with at least {required:g} m clearance")
        self.label, self.cell_state = label, cell_state
        self.available, self.required = available, required


def route(state, esdf, origin, cell, start, goal, planner="astar"):
    """Use the global planner on the saved map, with no goal snapping or unknown-space exploration."""
    cfg = _core.GridPlannerConfig()
    cfg.use_astar = planner == "astar"
    cfg.allow_unknown = False
    cfg.escape_radius = 0.0
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    # The online planner can clamp an external goal, escape an occupied start
    # or accept a nearby cell. An offline A-to-B query needs the actual endpoints.
    for label, xy in (("start", start), ("goal", goal)):
        pos = (xy - origin) / cell
        if not (0 <= pos[0] < state.shape[1] and 0 <= pos[1] < state.shape[0]):
            raise ValueError(f"{label} outside the map")
        x, y = np.floor(pos).astype(int)
        if state[y, x] != FREE or esdf[y, x] < cfg.inscribed:
            raise BlockedEndpoint(label, state[y, x], esdf[y, x], cfg.inscribed)
    result = _core.plan_path(_core.Grid(state, esdf, cell, origin), start, goal, cfg, 0.0)
    if not result.ok or result.goal_blocked:
        raise ValueError("No route through known free cells to the requested goal")
    # The C++ path has a single vertex when both positions occupy the same cell.
    return result.path if len(result.path) > 1 else np.stack((start, goal))


def plan(source: Path, output: Path, start, goal, planner="astar") -> dict:
    from realtime.navigation.route_view import write_view

    grid = load_grid(source)
    state, esdf, origin = grid.snapshot()
    points = route(state, esdf, origin, grid.cell, start, goal, planner)
    output.mkdir(parents=True, exist_ok=False)
    np.savetxt(output / "route.csv", points, delimiter=",", header="x_m,y_m", comments="", fmt="%.8f")
    write_view(output / "route.html", state, origin, grid.cell, points)
    return {"frame": "map", "planner": planner, "start": points[0].tolist(), "goal": points[-1].tolist(),
            "length_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), "points": len(points)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mapping = commands.add_parser("build", help="map a LiDAR + IMU bag and export a Nav2 trinary grid")
    mapping.add_argument("bag", type=Path)
    mapping.add_argument("output", type=Path, help="new directory")
    mapping.add_argument("--cloud", default="/utlidar/cloud_livox_mid360")
    mapping.add_argument("--imu", default="/utlidar/imu_livox_mid360")
    mapping.add_argument("--imu-delay", type=float, default=g1.IMU_STAMP_DELAY,
                         help="seconds to subtract once from IMU timestamps (default %(default)s)")
    mapping.add_argument("--rosbag", action="store_true", help="also write /tf, /odom and /scan to replay/")
    planning = commands.add_parser("plan", help="plan a path on a saved map without sending commands")
    planning.add_argument("source", type=Path, help="saved maps/ directory or a single map subdirectory")
    planning.add_argument("output", type=Path, help="new directory")
    planning.add_argument("--start", nargs=2, type=float, required=True, metavar=("X", "Y"))
    targets = planning.add_mutually_exclusive_group(required=True)
    targets.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"))
    targets.add_argument("--place", nargs=2, metavar=("FILE", "NAME"))
    planning.add_argument("--planner", choices=("astar", "dijkstra"), default="astar")
    localize = commands.add_parser("locate", help="read-only MID-360 pose page, no Linux control runtime required")
    localize.add_argument("source", type=Path, help="saved maps/ library")
    localize.add_argument("places", type=Path)
    localize.add_argument("--imu-delay", type=float, default=g1.IMU_STAMP_DELAY)
    localize.add_argument("--port", type=int, default=18764)
    feed = localize.add_mutually_exclusive_group(required=True)
    feed.add_argument("--stdin", action="store_true", help="SSH pipe from realtime/g1_adapter/lidar_stream.py")
    feed.add_argument("--bag", type=Path, help="rehearse with a ROS 2 factory recording at original speed")
    localize.add_argument("--record-bag", type=Path, help="with --stdin, preserve both raw CDR streams in a new local ROS 2 bag")
    localize.add_argument("--offset", type=float, default=0.0, help="start replay this many seconds into the recording")
    body = commands.add_parser("onboard", allow_abbrev=False, help="local read-only MID-360 localization and route preview on the G1")
    body.add_argument("source", type=Path, help="saved maps/ library")
    body.add_argument("places", type=Path)
    body.add_argument("--iface", required=True, help="DDS network interface on this computer")
    body.add_argument("--domain", type=int, default=0)
    body.add_argument("--imu-delay", type=float, default=g1.IMU_STAMP_DELAY)
    body.add_argument("--port", type=int, default=18766)
    body.add_argument("--output", type=Path, required=True, help="new local session directory for logs")
    body.add_argument("--record", action="store_true", help="also write this session's raw ROS 2 bag under MID360/")
    body.add_argument("--announce", action="store_true", help="ask the G1 speaker to announce the first valid map match once")
    station = commands.add_parser("station", allow_abbrev=False, help="serve the named waypoint page on loopback")
    station.add_argument("source", type=Path, help="saved maps/ library")
    station.add_argument("places", type=Path)
    station.add_argument("--port", type=int, default=18763)
    mode = station.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"), help="preview only, no robot connection")
    mode.add_argument("--observe", action="store_true", help="read the robot pose, preview on the saved map, never send a goal")
    mode.add_argument("--dispatch", action="store_true", help="allow real requests to an already armed navigation runtime")
    station.add_argument("--prefix", help="runtime channel prefix for --observe or --dispatch")
    a = parser.parse_args(argv)
    try:
        if a.command == "build":
            result = build(a.bag, a.output, a.cloud, a.imu, a.imu_delay, a.rosbag)
        elif a.command == "locate":
            from realtime.navigation.locate import locate

            if a.record_bag is not None and not a.stdin:
                parser.error("--record-bag requires --stdin")
            locate(a)
            return
        elif a.command == "onboard":
            from realtime.navigation.onboard import onboard

            onboard(a)
            return
        elif a.command == "station":
            from realtime.navigation.station import Station, serve

            serve(Station(a.source, a.places, a.start, a.prefix, observe=a.observe), a.port)
            return
        else:
            if a.place:
                from realtime.navigation.places import resolve_place
                from realtime.runtime.map_files import read_index

                q = resolve_place(Path(a.place[0]), a.place[1])
                if q["frame"] != read_index(a.source)["home"]:
                    raise ValueError("place frame does not match maps.json")
                a.goal = [q["x"], q["y"]]
            result = plan(a.source, a.output, a.start, a.goal, a.planner)
            if a.place:
                result.update(frame=q["frame"], label=q["label"], yaw=q["yaw"])
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
