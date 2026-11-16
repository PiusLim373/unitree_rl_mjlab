"""WBC: the Go2 + Z1 tracks a TCP pose while walking on cmd_vel (PAKE's commands,
one end-to-end policy for all 18 joints).

Built on Rough-Perceptive v2, the default walk. Stage 1 trains on flat ground, stage 2
on its rough terrain and 20 cm stairs (from stage 1). The TCP target is in the heading
frame (floor under the body, body yaw): it moves with walking, not with leaning, so the
body is free to crouch and lean to help the arm. Targets come from a bank of reachable
poses (scripts/build_tcp_bank.py); a curriculum widens the bank from the home pose out.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
  CurriculumTermCfg,
  MetricsTermCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
)
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

import src.tasks.velocity.mdp as vel_mdp
from src.assets.robots import get_go2_z1_robot_cfg
from src.assets.robots.unitree_go2_z1.go2_z1_constants import Z1_COLLISION_REGEX
from src.tasks.velocity.mdp import contact_fraction, self_collision_cost
from src.tasks.wbc.mdp import (
  TcpPoseCommandCfg,
  feet_motion_standing,
  payload_mass,
  tcp_orientation_tracking,
  tcp_pose_b,
  tcp_position_tracking,
  tcp_reach,
)

LEG_JOINTS = r".*_(hip|thigh|calf)_joint"
ARM_JOINTS = r"z1_joint[1-6]"
# The arm's geoms that must stay off the ground (the gripper may touch it).
ARM_LINK_GEOMS = (
  "z1_link00_collision", "z1_link02a_collision", "z1_link02b_collision", "z1_link02c_collision",
  "z1_link03a_collision", "z1_link03b_collision", "z1_link04_collision", "z1_link06_collision",
)
FOOT_SITES = ("FR", "FL", "RR", "RL")


def to_wbc_env_cfg(cfg: ManagerBasedRlEnvCfg, stage: int, play: bool = False) -> ManagerBasedRlEnvCfg:
  """Turn a Go2 Rough-Perceptive config into the WBC task's stage 1 or 2."""
  assert stage in (1, 2)
  cfg.scene.entities = {"robot": get_go2_z1_robot_cfg()}

  ##
  # Sensors: the arm against the robot (body, legs, itself) and against the ground.
  ##

  arm_touch = ContactSensorCfg(
    name="arm_touch",
    primary=ContactMatch(mode="geom", pattern=Z1_COLLISION_REGEX, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )
  arm_ground = ContactSensorCfg(
    name="arm_ground",
    primary=ContactMatch(mode="geom", pattern=ARM_LINK_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (arm_touch, arm_ground)

  ##
  # Commands.
  ##

  # Gentler walking than the plain walk while carrying the arm; a third stand still.
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (-0.6, 0.8)
  twist.ranges.lin_vel_y = (-0.4, 0.4)
  twist.ranges.ang_vel_z = (-1.0, 1.0)
  twist.rel_standing_envs = 0.3
  cfg.curriculum.pop("command_vel", None)

  # Stage 2 starts from stage 1's full reach; carry poses get likelier on harder terrain.
  cfg.commands["tcp"] = TcpPoseCommandCfg(
    resampling_time_range=(2.5, 7.0),
    move_time_range=(1.0, 3.0),
    reach=1.0 if stage == 2 or play else 0.1,
    carry_share=(0.1, 0.6) if stage == 2 else (0.1, 0.1),
    debug_vis=True,
  )

  ##
  # Observations: the target and the TCP, both in the body frame.
  ##

  tcp_terms = {
    "tcp_target": ObservationTermCfg(func=vel_mdp.generated_commands, params={"command_name": "tcp"}),
    "tcp_pose": ObservationTermCfg(
      func=tcp_pose_b, params={"command_name": "tcp"}, noise=Unoise(n_min=-0.01, n_max=0.01)
    ),
  }
  cfg.observations["actor"].terms.update(tcp_terms)
  cfg.observations["critic"].terms.update(tcp_terms)
  cfg.observations["critic"].terms["payload"] = ObservationTermCfg(
    func=payload_mass, params={"command_name": "tcp"}
  )

  ##
  # Actions: the arm moves further from its home pose than the legs do.
  ##

  joint_pos = cfg.actions["joint_pos"]
  assert isinstance(joint_pos, JointPositionActionCfg)
  joint_pos.scale = {LEG_JOINTS: 0.25, ARM_JOINTS: 0.75}

  ##
  # Rewards.
  ##

  # Two widths each: the wide one pulls from afar, the narrow one pays for precision.
  for name, func, std, weight in (
    ("tcp_position", tcp_position_tracking, 0.15, 1.0),
    ("tcp_position_fine", tcp_position_tracking, 0.04, 1.5),
    ("tcp_orientation", tcp_orientation_tracking, 0.8, 0.5),
    ("tcp_orientation_fine", tcp_orientation_tracking, 0.2, 0.75),
  ):
    cfg.rewards[name] = RewardTermCfg(func=func, weight=weight, params={"command_name": "tcp", "std": std})

  # Legs only, and loose: crouching and leaning help the arm reach.
  leg_std = {r".*_hip_joint": 0.25, r".*_thigh_joint": 0.5, r".*_calf_joint": 0.7}
  pose = cfg.rewards["pose"]
  pose.weight = 0.5
  pose.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(LEG_JOINTS,))
  for regime in ("std_standing", "std_walking", "std_running"):
    pose.params[regime] = leg_std
  cfg.rewards["body_orientation_l2"].weight = -0.3

  # At zero cmd_vel the feet stay put, but the leg joints are free (stand_still held
  # every joint to its default, the arm's included).
  del cfg.rewards["stand_still"]
  cfg.rewards["feet_still_standing"] = RewardTermCfg(
    func=feet_motion_standing,
    weight=-0.5,
    params={
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES),
    },
  )

  cfg.rewards["arm_joint_vel"] = RewardTermCfg(
    func=vel_mdp.joint_vel_l2, weight=-0.01, params={"asset_cfg": SceneEntityCfg("robot", joint_names=(ARM_JOINTS,))}
  )
  cfg.rewards["arm_torque"] = RewardTermCfg(
    func=vel_mdp.joint_torques_l2, weight=-5e-5,
    params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(ARM_JOINTS,))},
  )
  # Substeps (0-4 per step) with the arm pressing on the robot or the ground.
  cfg.rewards["arm_touch"] = RewardTermCfg(
    func=self_collision_cost, weight=-1.0, params={"sensor_name": "arm_touch", "force_threshold": 1.0}
  )
  cfg.rewards["arm_ground"] = RewardTermCfg(
    func=self_collision_cost, weight=-0.5, params={"sensor_name": "arm_ground", "force_threshold": 5.0}
  )
  cfg.metrics["arm_touch"] = MetricsTermCfg(
    func=contact_fraction, params={"sensor_name": "arm_touch", "force_threshold": 1.0}
  )
  cfg.metrics["arm_ground"] = MetricsTermCfg(
    func=contact_fraction, params={"sensor_name": "arm_ground", "force_threshold": 5.0}
  )

  ##
  # Events: a 0-1 kg object in the gripper each episode, the arm starts near home.
  ##

  cfg.events["payload"] = EventTermCfg(
    func=dr.body_mass,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("z1_payload",)),
      "operation": "abs",
      "ranges": (0.001, 1.0),
    },
  )
  cfg.events["reset_arm"] = EventTermCfg(
    func=vel_mdp.reset_joints_by_offset,
    mode="reset",
    params={
      "position_range": (-0.2, 0.2),
      "velocity_range": (0.0, 0.0),
      "asset_cfg": SceneEntityCfg("robot", joint_names=(ARM_JOINTS,)),
    },
  )

  ##
  # Curriculum: widen the target bank once the held targets are tracked (whole bank by 6000).
  ##

  if not play:
    cfg.curriculum["tcp_reach"] = CurriculumTermCfg(
      func=tcp_reach,
      params={
        "command_name": "tcp",
        "max_pos_err": 0.06,
        "max_ori_err": 0.3,
        "step": 0.1,
        "interval_steps": 50 * 24,
        "full_by_steps": 6000 * 24,
      },
    )

  ##
  # Terrain: stage 1 flat (the scan stays, reading flat, so stage 2 has the same inputs).
  ##

  if stage == 1:
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.curriculum.pop("terrain_levels", None)
    cfg.sim.njmax = 400
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = None

  cfg.viewer.distance = 2.0
  return cfg
