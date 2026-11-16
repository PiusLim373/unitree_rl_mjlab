"""Unitree Go2 with a Unitree Z1 arm (and gripper) on top of the body."""

from dataclasses import replace
from pathlib import Path

import mujoco

from src import SRC_PATH
from src.assets.robots.unitree_go2.go2_constants import (
  FULL_COLLISION,
  GO2_ARTICULATION,
  INIT_STATE as GO2_INIT_STATE,
  get_spec as get_go2_spec,
)
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets

##
# MJCF and assets.
##

Z1_XML: Path = (
  SRC_PATH / "assets" / "robots" / "unitree_go2_z1" / "xmls" / "z1.xml"
)
assert Z1_XML.exists()

# Arm base on the top centre of the Go2 body (base_link box half-height 0.057).
Z1_MOUNT_POS = (0.0, 0.0, 0.057)
Z1_PREFIX = "z1_"


def get_z1_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(Z1_XML))
  assets: dict[str, bytes] = {}
  update_assets(assets, Z1_XML.parent / "assets", spec.meshdir)
  spec.assets = assets
  return spec


def get_spec() -> mujoco.MjSpec:
  spec = get_go2_spec()
  z1 = get_z1_spec()
  spec.assets = {**spec.assets, **z1.assets}
  frame = spec.body("base_link").add_frame(pos=Z1_MOUNT_POS)
  spec.attach(z1, prefix=Z1_PREFIX, frame=frame)
  return spec


##
# Actuator config.
##

# Z1 limits from source/xacro/const.xacro: 30 Nm (joint2 60 Nm), 3.14 rad/s. Torque
# falls to 0 at that speed. Gains and armature are our own choice (no Z1 data).
Z1_TOP_SPEED = 3.1415

Z1_ACTUATOR_BASE = DcMotorActuatorCfg(
  target_names_expr=("z1_joint1",),
  stiffness=40.0,
  damping=3.0,
  effort_limit=30.0,
  saturation_effort=30.0,
  velocity_limit=Z1_TOP_SPEED,
  armature=0.01,
)
Z1_ACTUATOR_SHOULDER = replace(
  Z1_ACTUATOR_BASE,
  target_names_expr=("z1_joint2",),
  stiffness=60.0,
  damping=4.0,
  effort_limit=60.0,
  saturation_effort=60.0,
)
Z1_ACTUATOR_ELBOW = replace(Z1_ACTUATOR_BASE, target_names_expr=("z1_joint3",))
Z1_ACTUATOR_WRIST = replace(
  Z1_ACTUATOR_BASE,
  target_names_expr=("z1_joint[4-6]",),
  stiffness=20.0,
  damping=1.5,
)

GO2_Z1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    *GO2_ARTICULATION.actuators,
    Z1_ACTUATOR_BASE,
    Z1_ACTUATOR_SHOULDER,
    Z1_ACTUATOR_ELBOW,
    Z1_ACTUATOR_WRIST,
  ),
  soft_joint_pos_limit_factor=GO2_ARTICULATION.soft_joint_pos_limit_factor,
)

##
# Keyframes.
##

# Arm folded forward over the body: the TCP sits above the front of the body.
Z1_HOME = {
  "z1_joint1": 0.0,
  "z1_joint2": 0.785,
  "z1_joint3": -0.261,
  "z1_joint4": -0.523,
  "z1_joint5": 0.0,
  "z1_joint6": 0.0,
}

INIT_STATE = replace(
  GO2_INIT_STATE,
  joint_pos={**GO2_INIT_STATE.joint_pos, **Z1_HOME},
)

##
# Collision config.
##

# As the Go2's FULL_COLLISION, and the arm also collides with the Go2 and itself
# (MuJoCo skips parent-child pairs, so the arm base on the body is exempt).
Z1_COLLISION_REGEX = r"^z1_.*_collision$"
GO2_Z1_COLLISION = replace(
  FULL_COLLISION,
  conaffinity={Z1_COLLISION_REGEX: 1, ".*_collision": 0},
)

##
# Final config.
##


def get_go2_z1_robot_cfg() -> EntityCfg:
  """Get a fresh Go2 + Z1 robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(GO2_Z1_COLLISION,),
    spec_fn=get_spec,
    articulation=GO2_Z1_ARTICULATION,
  )
