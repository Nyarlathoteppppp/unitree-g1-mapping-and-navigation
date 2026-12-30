"""LiDAR-only mapping, named waypoints and offline routing, using synthetic inputs."""
import json

import numpy as np
import pytest
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

from realtime.g1_adapter.messages import FACTORY_POINT, GRAVITY, encode_cloud, encode_imu
from realtime.mapping.global_grid import DROP, FREE, OBSTACLE, UNKNOWN
from realtime.navigation import lidar
from realtime.runtime.map_files import read_index
from realtime.simulation.synthetic import walk
from realtime.simulation.world import World


@pytest.fixture(scope="module")
def mapped(tmp_path_factory):
    root = tmp_path_factory.mktemp("lidar")
    bag, output = root / "input", root / "output"
    room = World(name="room")
    room.floor(-3, -2, 5, 2).wall(-3, -2, 5, -2).wall(-3, 2, 5, 2).wall(-3, -2, -3, 2).wall(5, -2, 5, 2)
    data = walk(room, 4.0, points=6000, seed=4)
    store = get_typestore(Stores.ROS2_HUMBLE)
    with Writer(bag, version=8) as writer:
        imu = writer.add_connection("/imu", "sensor_msgs/msg/Imu", typestore=store)
        cloud = writer.add_connection("/cloud", "sensor_msgs/msg/PointCloud2", typestore=store)
        for row in data.imu:
            writer.write(imu, round(row[0] * 1e9), encode_imu(row[0], row[1:4], row[4:] / GRAVITY))
        for scan in data.scans:
            points = np.zeros(len(scan.xyz), FACTORY_POINT)
            points["x"], points["y"], points["z"] = scan.xyz.T
            points["time"] = scan.rel_time * 1e9
            writer.write(cloud, round(scan.t_end * 1e9), encode_cloud(scan.t0, points))
    summary = lidar.build(bag, output, "/cloud", "/imu", 0., True)
    assert summary["input_clouds"] == summary["processed_scans"] == len(data.scans)
    assert summary["input_imu"] == len(data.imu)
    return bag, output, summary


def test_two_topic_replay(mapped, tmp_path):
    bag, output, summary = mapped
    assert json.loads((output / "summary.json").read_text()) == summary
    assert summary["cells"]["free"] > 0 and summary["cells"]["obstacle"] > 0
    for name in ("map.html", "map.yaml", "map.pgm", "maps/maps.json"):
        assert (output / name).is_file()
    n = summary["integrated_scans"]
    assert n == summary["replay_scans"] > 0
    with AnyReader([output / "replay"]) as reader:
        assert {c.topic: c.msgcount for c in reader.connections} == {"/tf": n, "/scan": n, "/odom": n}
    with pytest.raises(FileExistsError):
        lidar.build(bag, output, "/cloud", "/imu", 0., False)
    with pytest.raises(ValueError, match="Expected a scan topic"):
        lidar.build(bag, tmp_path / "missing", "/other", "/imu", 0., False)


@pytest.mark.parametrize("planner", ["astar", "dijkstra"])
def test_plan_alias_in_saved_frame(mapped, tmp_path, capsys, planner):
    source = mapped[1] / "maps"
    home = read_index(source)["home"]
    places, output = tmp_path / "places.json", tmp_path / "plan"
    table = {"frame": home, "places": {"工作台": {"x": 1.025, "y": 0.025, "yaw": 0.5, "aliases": ["去工作台"]}}}
    places.write_text(json.dumps(table))
    args = ["plan", str(source), str(output), "--start", "-0.975", "0.025", "--place", str(places), "去工作台", "--planner", planner]
    lidar.main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["planner"] == planner and result["frame"] == home
    assert result["label"] == "工作台" and result["yaw"] == 0.5
    assert result["length_m"] == pytest.approx(2.0)
    points = np.loadtxt(output / "route.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(points[[0, -1]], [[-0.975, 0.025], [1.025, 0.025]])
    assert (output / "route.html").is_file()
    table["frame"] = "different"
    places.write_text(json.dumps(table))
    with pytest.raises(SystemExit) as exc:
        lidar.main(args)
    assert exc.value.code == 2 and "frame does not match" in capsys.readouterr().err


@pytest.mark.parametrize("barrier", [UNKNOWN, OBSTACLE, DROP])
@pytest.mark.parametrize("planner", ["astar", "dijkstra"])
def test_no_shortcut_or_snapping(barrier, planner):
    state = np.full((8, 16), FREE, np.uint8)
    esdf = np.ones_like(state, np.float32)
    state[:, 7] = barrier
    start, goal = (0.25, 0.35), (1.15, 0.35)
    with pytest.raises(ValueError, match="No route"):
        lidar.route(state, esdf, np.zeros(2), 0.1, start, goal, planner)
    with pytest.raises(ValueError, match="goal requires a free cell"):
        lidar.route(state, esdf, np.zeros(2), 0.1, start, (0.75, 0.35), planner)
    state[6:, 7] = FREE
    path = lidar.route(state, esdf, np.zeros(2), 0.1, start, goal, planner)
    assert path[:, 1].max() > 0.6


def test_boundaries_clearance_and_same_cell():
    state = np.full((8, 8), FREE, np.uint8)
    esdf = np.ones_like(state, np.float32)
    args = state, esdf, np.zeros(2), 0.1
    start, goal = (0.21, 0.31), (0.29, 0.39)
    np.testing.assert_allclose(lidar.route(*args, start, goal), [start, goal])
    with pytest.raises(ValueError, match="goal outside"):
        lidar.route(*args, start, (0.8, 0.4))
    with pytest.raises(ValueError, match="start outside"):
        lidar.route(*args, (-0.01, 0.3), goal)
    esdf[3, 2] = 0.2
    with pytest.raises(ValueError, match="start requires a free cell"):
        lidar.route(*args, start, goal)
