"""Build the WBC task's bank of reachable TCP targets (Go2 + Z1), PAKE-style.

Samples body height/roll/pitch and the 6 arm joints (wrist roll within +-90 deg),
computes the TCP pose by forward kinematics and keeps the poses that the robot could hold:
  - TCP at least 3 cm above the floor, the arm and body (base, hips) off the floor,
  - the arm touching neither the Go2 nor itself,
  - hips within leg reach of the floor,
  - the whole robot's centre of mass (with the heaviest payload, 1 kg) 3 cm inside the feet.
Legs stay in the standing pose for the collision checks (so only base and hips are
checked against the floor; a crouch folds the real legs).

Poses are in the heading frame: origin on the floor under the body centre, x forward
along the body's heading, z up. Saved to src/tasks/wbc/data/tcp_bank_go2z1.npz.

  python scripts/build_tcp_bank.py
"""

import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import tyro

from src.assets.robots.unitree_go2_z1.go2_z1_constants import Z1_HOME, get_spec

OUT = Path("src/tasks/wbc/data/tcp_bank_go2z1.npz")
LEGS = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf")]
ARM = [f"z1_joint{i}" for i in range(1, 7)]
STAND = np.array([0.0, 0.9, -1.8] * 4)
THIGHS = [f"{leg}_thigh" for leg in ("FL", "FR", "RL", "RR")]


@dataclass(frozen=True)
class BankConfig:
  size: int = 200_000
  max_samples: int = 4_000_000
  seed: int = 0
  height: tuple[float, float] = (0.16, 0.34)
  roll: tuple[float, float] = (-0.35, 0.35)
  pitch: tuple[float, float] = (-0.45, 0.45)
  soft_limit: float = 0.9
  """Arm joints within this share of their range (the task's soft joint limits)."""
  wrist_roll: float = 1.57
  """Wrist roll (joint6, about the gripper axis) within +- this (rad)."""
  tcp_min_z: float = 0.03
  thigh_z: tuple[float, float] = (0.12, 0.38)
  feet_x: float = 0.19
  feet_y: float = 0.14
  com_margin: float = 0.03
  payload: float = 1.0
  nominal_height: float = 0.28
  """Body height of the home pose (the curriculum's start)."""


def euler_quat(roll: float, pitch: float) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_euler2Quat(q, np.array([roll, pitch, 0.0]), "XYZ")
  return q


def main():
  cfg = tyro.cli(BankConfig, prog=sys.argv[0])
  if not Path("scripts/train.py").exists():
    sys.exit("Run from the unitree_rl_mjlab folder.")
  spec = get_spec()
  spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
  m = spec.compile()
  d = mujoco.MjData(m)
  m.body_mass[m.body("z1_payload").id] = cfg.payload

  leg_q = np.array([m.joint(j).qposadr[0] for j in LEGS])
  arm_q = np.array([m.joint(j).qposadr[0] for j in ARM])
  lo, hi = m.jnt_range[[m.joint(j).id for j in ARM]].T
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * cfg.soft_limit
  wrist = ARM.index("z1_joint6")
  half[wrist] = min(half[wrist], cfg.wrist_roll)
  tcp = m.site("z1_tcp").id
  base = m.body("base_link").id
  thighs = [m.body(b).id for b in THIGHS]
  floor = m.geom("floor").id
  arm_geoms = {i for i in range(m.ngeom) if m.geom(i).name.startswith("z1_")}
  body_geoms = {i for i in range(m.ngeom) if re.match(r"^(base\d|[FR][LR]_hip)_collision$", m.geom(i).name)}

  def pose(h, roll, pitch, arm):
    d.qpos[:] = 0
    d.qpos[2] = h
    d.qpos[3:7] = euler_quat(roll, pitch)
    d.qpos[leg_q] = STAND
    d.qpos[arm_q] = arm
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_collision(m, d)

  def tcp_pose():
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, d.site_xmat[tcp])
    return d.site_xpos[tcp].copy(), q

  rng = np.random.default_rng(cfg.seed)
  keep_pos, keep_quat, keep_torso, keep_arm = [], [], [], []
  rejected = {"tcp_low": 0, "hip_reach": 0, "floor": 0, "arm_touch": 0, "tips_over": 0}
  t0 = time.time()
  n = 0
  while len(keep_pos) < cfg.size and n < cfg.max_samples:
    n += 1
    h = rng.uniform(*cfg.height)
    roll = rng.uniform(*cfg.roll)
    pitch = rng.uniform(*cfg.pitch)
    arm = mid + rng.uniform(-1, 1, 6) * half
    pose(h, roll, pitch, arm)
    if d.site_xpos[tcp, 2] < cfg.tcp_min_z:
      rejected["tcp_low"] += 1
      continue
    thigh_z = d.xpos[thighs, 2]
    if thigh_z.min() < cfg.thigh_z[0] or thigh_z.max() > cfg.thigh_z[1]:
      rejected["hip_reach"] += 1
      continue
    reason = None
    for c in d.contact[: d.ncon]:
      g1, g2 = c.geom1, c.geom2
      if floor in (g1, g2):
        other = g2 if g1 == floor else g1
        if other in arm_geoms or other in body_geoms:
          reason = "floor"
          break
      elif g1 in arm_geoms or g2 in arm_geoms:
        reason = "arm_touch"
        break
    if reason:
      rejected[reason] += 1
      continue
    com = d.subtree_com[base, :2] - d.qpos[:2]
    if (abs(com[0]) > cfg.feet_x - cfg.com_margin) or (abs(com[1]) > cfg.feet_y - cfg.com_margin):
      rejected["tips_over"] += 1
      continue
    p, q = tcp_pose()
    keep_pos.append(p)
    keep_quat.append(q)
    keep_torso.append((h, roll, pitch))
    keep_arm.append(arm)

  home = np.array([Z1_HOME[j] for j in ARM])
  pose(cfg.nominal_height, 0.0, 0.0, home)
  home_pos, home_quat = tcp_pose()

  pos = np.array(keep_pos, dtype=np.float32)
  OUT.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    OUT,
    tcp_pos=pos,
    tcp_quat=np.array(keep_quat, dtype=np.float32),
    torso=np.array(keep_torso, dtype=np.float16),
    arm=np.array(keep_arm, dtype=np.float16),
    home_pos=home_pos.astype(np.float32),
    home_quat=home_quat.astype(np.float32),
    config=json.dumps(asdict(cfg)),
  )
  print(f"kept {len(pos)} of {n} samples ({len(pos) / n:.1%}) in {time.time() - t0:.0f} s; rejected {rejected}")
  print(f"TCP x {pos[:, 0].min():.2f}..{pos[:, 0].max():.2f}  y {pos[:, 1].min():.2f}..{pos[:, 1].max():.2f}  "
        f"z {pos[:, 2].min():.2f}..{pos[:, 2].max():.2f}; home {np.round(home_pos, 3)}")
  print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
  main()
