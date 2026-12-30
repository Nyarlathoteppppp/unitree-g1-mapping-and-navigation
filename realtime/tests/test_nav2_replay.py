"""Round-trip synthetic, deskewed scans with a tilted, offset LiDAR."""
from dataclasses import replace

import numpy as np
import pytest
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import WriterError

from realtime.geometry import inv, make, quat_to_matrix, rot, transform
from realtime.navigation.nav2_replay import Nav2Replay
from realtime.runtime.messages import ScanPacket


def xyz(v):
    return [v.x, v.y, v.z]


def matrix(tr):
    q = tr.rotation
    return make(quat_to_matrix([*xyz(q), q.w]), xyz(tr.translation))


def test_bag_scan_and_odometry(tmp_path):
    path = tmp_path / "office"
    T_map_odom = make(rot("z", -0.6) @ rot("x", 0.03), [-3., 4., 0.1])
    T_odom_body = make(rot("z", 1.2), [8., -2., -1.27])
    T_body_imu = make(rot("y", 0.4) @ rot("x", np.pi), [0.12, -0.09, 1.25])
    T_imu_lidar = make(t=[-0.011, -0.02329, 0.04412])
    centre = (T_body_imu @ T_imu_lidar)[:3, 3].copy()
    centre[2] = 0.
    # Two hits straight ahead, left, rear (both sides of the wrap), ground and ceiling.
    offsets = np.array([[3., 0., 0.5], [2., 0., 1.1], [0., 1., 0.3], [-2., 0.001, 0.6],
                        [-4., -0.001, 0.6], [0., -0.5, 0.03], [0., -1., 1.55]])
    points = transform(inv(T_body_imu), offsets + centre).astype(np.float32)
    packet = ScanPacket(t=23.75, session=1., index=1, T_odom_imu=T_odom_body @ T_body_imu, points=points,
                        trajectory=np.empty((0, 0)), moving=np.array([1]), cleared=np.empty((0, 3)),
                        sigma=0.02, trusted=True, ground_offset=-1.25, T_imu_body=inv(T_body_imu), local=None)
    velocity = np.array([0.3, -0.1, 0.7])
    with Nav2Replay(path, T_imu_lidar=T_imu_lidar) as writer:
        writer.write(packet, T_map_odom, T_odom_body, velocity)
        empty = replace(packet, t=23.85, index=2, points=points[:0], moving=np.array([], dtype=int))
        writer.write(empty, T_map_odom, T_odom_body, velocity)

    with AnyReader([path]) as reader:
        assert set(reader.topics) == {"/tf", "/scan", "/odom"}
        frames = {}
        for c, ns, raw in reader.messages():
            msg = reader.deserialize(raw, c.msgtype)
            stamps = [tf.header.stamp for tf in msg.transforms] if c.topic == "/tf" else [msg.header.stamp]
            assert all(stamp.sec * 10**9 + stamp.nanosec == ns for stamp in stamps)
            frames.setdefault(ns, {})[c.topic] = msg
        assert reader.message_count == 6
    first, second = frames[23_750_000_000], frames[23_850_000_000]
    transforms = {(tf.header.frame_id, tf.child_frame_id): matrix(tf.transform) for tf in first["/tf"].transforms}
    map_body = transforms["map", "odom"] @ transforms["odom", "base_link"]
    np.testing.assert_allclose(map_body[:2, 3], (T_map_odom @ T_odom_body)[:2, 3])
    np.testing.assert_allclose(map_body[2], [0, 0, 1, 0])
    planar = T_odom_body.copy()
    planar[2, 3] = 0.
    np.testing.assert_allclose(transforms["odom", "base_link"], planar)
    np.testing.assert_allclose(transforms["base_link", "scan"], make(t=centre), atol=1e-8)

    odom = first["/odom"]
    assert (odom.header.frame_id, odom.child_frame_id) == ("odom", "base_link")
    np.testing.assert_allclose(xyz(odom.pose.pose.position), planar[:3, 3])
    q = odom.pose.pose.orientation
    np.testing.assert_allclose(quat_to_matrix([*xyz(q), q.w]), T_odom_body[:3, :3])
    assert xyz(odom.twist.twist.linear) == [0.3, -0.1, 0.]
    assert xyz(odom.twist.twist.angular) == [0., 0., 0.7]

    scan = first["/scan"]
    assert scan.header.frame_id == "scan" and scan.time_increment == 0.
    theta = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
    assert theta[-1] == pytest.approx(scan.angle_max)
    hits = ~np.isnan(scan.ranges)
    np.testing.assert_allclose(theta[hits], [-np.pi, 0., np.pi / 2], atol=1e-6)
    np.testing.assert_allclose(scan.ranges[hits], [2., 2., 1.], atol=1e-6)
    assert np.isnan(second["/scan"].ranges).all()
    assert second["/scan"].scan_time == pytest.approx(0.1)


def test_existing_bag_preserved(tmp_path):
    with pytest.raises(WriterError):
        Nav2Replay(tmp_path)
