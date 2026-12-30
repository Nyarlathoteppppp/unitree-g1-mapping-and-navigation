"""Standalone on a G1 with a working factory Python SDK (including Python 3.8).

Run over a binary SSH pipe into 'lidar locate --stdin'. Two readers, no service calls,
no writers and no robot runtime. Stdout is a sequence of <kind:1, size:u32 LE, CDR>.
"""
import argparse
from dataclasses import dataclass
import importlib.metadata
import os
from pathlib import Path
import struct
import sys
import time


def stream(output, iface, domain_id=0):
    from xml.sax.saxutils import quoteattr

    version = importlib.metadata.version("cyclonedds")
    if not version.startswith("0.10."):
        raise SystemExit("Need the G1 CycloneDDS 0.10.x environment, found " + version)
    from cyclonedds.domain import Domain, DomainParticipant
    from cyclonedds.idl import IdlStruct, types
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader, ddspy_take
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Quaternion_, Vector3_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

    @dataclass
    class Imu_(IdlStruct, typename="sensor_msgs.msg.dds_.Imu_"):
        header: Header_
        orientation: Quaternion_
        orientation_covariance: types.array[types.float64, 9]
        angular_velocity: Vector3_
        angular_velocity_covariance: types.array[types.float64, 9]
        linear_acceleration: Vector3_
        linear_acceleration_covariance: types.array[types.float64, 9]

    xml = ('<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface name=' +
           quoteattr(iface) + ' /></Interfaces></General></Domain></CycloneDDS>')
    domain = Domain(domain_id, xml)  # hold the configured domain open for the lifetime of the readers
    dp = DomainParticipant(domain_id)
    readers = []
    for kind, name, cls, count in [(b"I", "imu", Imu_, 256), (b"C", "cloud", PointCloud2_, 24)]:
        topic = Topic(dp, "rt/utlidar/" + name + "_livox_mid360", cls)
        qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(count))
        readers.append((kind, DataReader(dp, topic, qos=qos)))
    print("MID-360 read-only on", iface, "domain", domain_id, "CycloneDDS", version, file=sys.stderr)
    # Large scans can be dropped even when the much smaller IMU messages arrive steadily.
    cap = Path("/proc/sys/net/core/rmem_max")
    if cap.is_file():
        print("Linux rmem_max", cap.read_text().strip(), "bytes", file=sys.stderr)
    heartbeat = 0.0
    while True:
        if time.monotonic() >= heartbeat:
            # Detect a closed SSH pipe even when the driver publishes no data.
            output.write(struct.pack("<cI", b"H", 0))
            heartbeat = time.monotonic() + 1
        for kind, reader in readers:
            samples = ddspy_take(reader._ref, 128)
            if isinstance(samples, int):
                raise SystemExit("MID-360 DDS read failed: " + str(samples))
            for data, info in samples:
                if info.valid_data:
                    output.write(struct.pack("<cI", kind, len(data)))
                    output.write(data)
        output.flush()
        time.sleep(0.005)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iface", default="eth0")
    parser.add_argument("--domain", type=int, default=0, help="DDS domain, use a separate domain for loopback tests")
    args = parser.parse_args()
    # Keep any text printed by the installed SDK off the binary channel.
    try:
        with os.fdopen(os.dup(1), "wb") as out:
            os.dup2(2, 1)
            stream(out, args.iface, args.domain)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
