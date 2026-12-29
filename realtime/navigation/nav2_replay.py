"""Write a ROS 2 bag for offline comparison with the G1 grid, without a ROS installation.

The caller supplies registered packets and the corresponding transforms at scan end.
This replays estimated poses, not sensor inputs for running another odometry filter.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

from realtime.geometry import inv, make, matrix_to_quat, rot, transform, yaw_of
from realtime.runtime.messages import ScanPacket


_BEAMS = 720
_STEP = 2 * np.pi / _BEAMS
_MAX_RANGE = 40.0  # G1 LIO default [m]


def _project(packet: ScanPacket, T_odom_body: np.ndarray, origin_imu: np.ndarray):
    """Place scan at the LiDAR optical centre projected onto the local ground.

    Axes follow the levelled base_link (+X forward, +Y left). The IMU, LiDAR
    and pelvis have different origins, and the sensor tilts as the body moves.
    """
    T_body_imu = inv(T_odom_body) @ packet.T_odom_imu
    origin = transform(T_body_imu, origin_imu)
    origin[2] = 0
    x, y, z = (transform(T_body_imu, packet.points) - origin).T
    r = np.hypot(x, y)
    # Project the local map's obstacle height band, not a true planar sweep.
    keep = (z > 0.06) & (z <= 1.40) & (r > 0) & (r <= _MAX_RANGE)
    angle = np.arctan2(y[keep], x[keep])
    beam = np.rint((angle + np.pi) / _STEP).astype(int) % _BEAMS
    ranges = np.full(_BEAMS, np.inf, np.float32)
    np.minimum.at(ranges, beam, r[keep])
    ranges[np.isinf(ranges)] = np.nan  # no return in this band is not evidence of free space
    return make(t=origin), ranges


class Nav2Replay:
    """Stream /tf, /odom and /scan into a new SQLite bag. Never publish commands."""

    def __init__(self, path: str | Path, *, T_imu_lidar: np.ndarray | None = None):
        if T_imu_lidar is None:
            from realtime.config.g1 import T_IMU_LIDAR

            T_imu_lidar = T_IMU_LIDAR
        self._origin = np.asarray(T_imu_lidar, float)[:3, 3]
        self._bag = Writer(path, version=8)
        self._store = get_typestore(Stores.ROS2_HUMBLE)
        self._connections = {}
        self._previous = None

    def __enter__(self):
        self._bag.open()
        return self

    def __exit__(self, *exc):
        return self._bag.__exit__(*exc)

    def _emit(self, topic, ns, msg):
        if topic not in self._connections:
            self._connections[topic] = self._bag.add_connection(topic, msg.__msgtype__, typestore=self._store)
        self._bag.write(self._connections[topic], ns, self._store.serialize_cdr(msg, msg.__msgtype__))

    def write(self, packet: ScanPacket, T_map_odom: np.ndarray, T_odom_body: np.ndarray, velocity: np.ndarray) -> None:
        """Use FrontEnd.body_pose(packet.t) for T_odom_body and body-frame (vx, vy, wz)."""
        types = self._store.types
        ns = round(packet.t * 1e9)
        stamp = types["builtin_interfaces/msg/Time"](*divmod(ns, 10**9))
        Header = types["std_msgs/msg/Header"]
        Vector = types["geometry_msgs/msg/Vector3"]
        Quaternion = types["geometry_msgs/msg/Quaternion"]

        def tf(parent, child, T):
            tr = types["geometry_msgs/msg/Transform"](Vector(*T[:3, 3]), Quaternion(*matrix_to_quat(T[:3, :3])))
            return types["geometry_msgs/msg/TransformStamped"](Header(stamp, parent), child, tr)

        T_body_scan, ranges = _project(packet, T_odom_body, self._origin)
        # The LIO starts at the IMU, leaving ground roughly 1.2 m below z=0.
        # Project only after filtering heights. Keep corrected map XY even if
        # a loop closure changed roll or pitch, and put the planar TFs at z=0.
        corrected = T_map_odom @ T_odom_body
        map_body = make(rot("z", yaw_of(corrected)), [*corrected[:2, 3], 0.])
        odom_body = T_odom_body.copy()
        odom_body[2, 3] = 0.
        body = tf("odom", "base_link", odom_body)
        transforms = [tf("map", "odom", map_body @ inv(odom_body)), body, tf("base_link", "scan", T_body_scan)]
        self._emit("/tf", ns, types["tf2_msgs/msg/TFMessage"](transforms))

        vx, vy, wz = velocity
        position = types["geometry_msgs/msg/Point"](*odom_body[:3, 3])
        pose = types["geometry_msgs/msg/Pose"](position, body.transform.rotation)
        twist = types["geometry_msgs/msg/Twist"](Vector(vx, vy, 0.), Vector(0., 0., wz))
        # ScanPacket does not carry pose or velocity covariance matrices.
        self._emit("/odom", ns, types["nav_msgs/msg/Odometry"](
            body.header, body.child_frame_id,
            types["geometry_msgs/msg/PoseWithCovariance"](pose, np.zeros(36)),
            types["geometry_msgs/msg/TwistWithCovariance"](twist, np.zeros(36))))

        # All returns have already been deskewed to one instant.
        dt = 0. if self._previous is None else (ns - self._previous) * 1e-9
        self._emit("/scan", ns, types["sensor_msgs/msg/LaserScan"](
            Header(stamp, "scan"), -np.pi, np.pi - _STEP, _STEP, 0., dt,
            0., _MAX_RANGE, ranges, np.empty(0, np.float32)))
        self._previous = ns
