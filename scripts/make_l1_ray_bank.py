"""Script to make the Sim2Sim L1 ray bank (simulate/src/l1_cloud.h) from a real /utlidar/cloud bag.

The L1's scan pattern is sparse and never repeats, so the simulator replays real scans: each real
point becomes a direction in the cloud frame (utlidar_lidar) with its time, intensity and ring, and
the simulator casts it in the sim scene. The L1 never sees its own body (none of its points land
there on flat ground), so every direction is cast; the legs block rays in the sim as on the robot.

Writes simulate/data/l1_rays.bin (little endian):
  header: "L1RB", uint32 version 1, uint32 clouds, float32 period (s between clouds)
  per cloud: uint32 points, then per point 10 bytes: int16 direction x, y, z (unit vector * 32767),
    uint16 time (2 us steps after the cloud stamp), uint8 intensity, uint8 ring

Needs the ROS 2 Python (rosbag2_py), not the conda env. Run from the repo root:
  source /opt/ros/<distro>/setup.bash
  python3 scripts/make_l1_ray_bank.py ../robot_logs/terrain_bags/stairs2_20261118_102014/bag
"""

import argparse
import struct
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

OUT = Path("simulate/data/l1_rays.bin")
TIME_STEP = 2e-6


def main(bag: str, skip: int, clouds: int) -> None:
  reader = rosbag2_py.SequentialReader()
  reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
  reader.set_filter(rosbag2_py.StorageFilter(topics=["/utlidar/cloud"]))
  msg_type = get_message("sensor_msgs/msg/PointCloud2")

  stamps, scans = [], []
  index = 0
  while reader.has_next() and len(scans) < clouds:
    _, raw, _ = reader.read_next()
    index += 1
    if index <= skip:
      continue
    m = deserialize_message(raw, msg_type)
    off = {f.name: f.offset for f in m.fields}
    dt = np.dtype({"names": ["x", "y", "z", "intensity", "ring", "time"],
                   "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f4"],
                   "offsets": [off[k] for k in ("x", "y", "z", "intensity", "ring", "time")],
                   "itemsize": m.point_step})
    a = np.frombuffer(bytes(m.data), dt, count=m.width * m.height)
    p = np.stack([a["x"], a["y"], a["z"]], 1).astype(float)
    r = np.linalg.norm(p, axis=1)
    ok = np.isfinite(r) & (r > 1e-3)
    a, p, r = a[ok], p[ok], r[ok]
    stamps.append(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)
    scans.append((p / r[:, None], a["time"], a["intensity"], a["ring"]))
  if len(scans) < 2:
    raise SystemExit(f"only {len(scans)} clouds after skipping {skip}")

  period = float(np.median(np.diff(stamps)))
  OUT.parent.mkdir(parents=True, exist_ok=True)
  points = 0
  with OUT.open("wb") as f:
    f.write(b"L1RB" + struct.pack("<IIf", 1, len(scans), period))
    for d, t, intensity, ring in scans:
      rec = np.zeros(len(d), np.dtype([("d", "<i2", 3), ("t", "<u2"), ("i", "u1"), ("ring", "u1")]))
      rec["d"] = np.rint(d * 32767.0)
      rec["t"] = np.clip(np.rint(t / TIME_STEP), 0, 65535)
      rec["i"] = np.clip(np.rint(intensity), 0, 255)
      rec["ring"] = np.clip(ring, 0, 255)
      f.write(struct.pack("<I", len(d)))
      f.write(rec.tobytes())
      points += len(d)
  print(f"wrote {OUT}: {len(scans)} clouds every {period * 1000:.1f} ms, {points / len(scans):.0f} points each, "
        f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("bag", help="rosbag2 folder with /utlidar/cloud")
  ap.add_argument("--skip", type=int, default=50, help="clouds to skip at the start (flat walking follows)")
  ap.add_argument("--clouds", type=int, default=200, help="clouds to keep (~15 per second)")
  args = ap.parse_args()
  main(args.bag, args.skip, args.clouds)
