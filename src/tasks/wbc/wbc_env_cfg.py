"""WBC: the Go2 + Z1 tracks a TCP pose while walking on cmd_vel (PAKE's commands,
one end-to-end policy for all 18 joints).

Built on Rough-Perceptive (v3, the instant L1 scan). Stage 1 trains on the easiest part
of its terrain, stage 2 on all of it with 20 cm stairs (from stage 1). The TCP target is
in the heading frame (floor under the body, body yaw): it moves with walking, not with
leaning, so the body is free to crouch and lean to help the arm. Targets come from a bank
of reachable poses (scripts/build_tcp_bank.py); a curriculum widens the bank from the home
pose out.

v2: v1's stage 1 was flat, and stage 2 only half undid that gait (shins and chin hit
small bumps). The walking costs now apply from stage 1, and the scan cuts the arm out.

v3: the WBC walked lower than the plain walk on the same body (the arm's weight doesn't
force it), and caught its shins and chin on steps. Walking costs height below the plain
walk's, except while reaching low.

v4: on turn-rate commands (what Nav2 and the joystick send) the WBC turned away on taller
stairs and walked along the steps at full speed (body-frame tracking pays the same).
Stage 2 holds the heading the commanded turns lead to (the yaw command pulls back to it,
as the deploy controller does) and costs drift from it.
"""

from dataclasses import fields, replace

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
from mjlab.utils.noise import NoiseModelWithAdditiveBiasCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

import src.tasks.velocity.mdp as vel_mdp
from src.assets.robots import get_go2_z1_robot_cfg
from src.assets.robots.unitree_go2_z1.go2_z1_constants import Z1_COLLISION_REGEX
from src.tasks.velocity.mdp import contact_fraction, self_collision_cost
from src.tasks.velocity.mdp.instant_scan import InstantScan
from src.tasks.wbc.mdp import (
  ArmCutoutScan,
  HeadingHoldVelocityCommandCfg,
  TcpPoseCommandCfg,
  action_rate_joints,
  body_lean_excess,
  feet_motion_standing,
  heading_drift,
  payload_mass,
  penalty_ramp,
  tcp_error_b,
  tcp_orientation_tracking,
  tcp_pose_b,
  tcp_position_tracking,
  tcp_reach,
  walking_height_shortfall,
)

LEG_JOINTS = r".*_(hip|thigh|calf)_joint"
ARM_JOINTS = r"z1_joint[1-6]"
# The arm's geoms that must stay off the ground (the gripper may touch it).
ARM_LINK_GEOMS = (
  "z1_link00_collision", "z1_link02a_collision", "z1_link02b_collision", "z1_link02c_collision",
  "z1_link03a_collision", "z1_link03b_collision", "z1_link04_collision", "z1_link06_collision",
)
FOOT_SITES = ("FR", "FL", "RR", "RL")
# The arm's line for the scan's cutout: shoulder, elbow, wrist, gripper, then the TCP.
ARM_CUTOUT_BODIES = ("z1_link02", "z1_link03", "z1_link04", "z1_link06")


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
  # Stage 2: turn-rate commands hold a heading (mjlab's command forgets it; stage 1 has no
  # tall steps to turn away from).
  if stage == 2:
    twist = HeadingHoldVelocityCommandCfg(**{f.name: getattr(twist, f.name) for f in fields(twist)})
    cfg.commands["twist"] = twist

  # Stage 2 starts from stage 1's full reach; carry poses get likelier on harder terrain.
  cfg.commands["tcp"] = TcpPoseCommandCfg(
    resampling_time_range=(2.5, 7.0),
    move_time_range=(1.0, 3.0),
    reach=1.0 if stage == 2 or play else 0.1,
    carry_share=(0.1, 0.6) if stage == 2 else (0.1, 0.1),
    debug_vis=True,
  )

  ##
  # Observations: the target, the TCP and the gap between them, in the body frame.
  ##

  # The gripper pose comes from the arm's encoders (forward kinematics): mm-level noise,
  # plus an offset fixed per episode (calibration, gear play). More per-step noise
  # makes the arm chase it.
  tcp_noise = NoiseModelWithAdditiveBiasCfg(
    noise_cfg=Unoise(n_min=-0.002, n_max=0.002),
    bias_noise_cfg=Unoise(operation="abs", n_min=-0.005, n_max=0.005),
    sample_bias_per_component=True,
  )
  tcp_terms = {
    "tcp_target": ObservationTermCfg(func=vel_mdp.generated_commands, params={"command_name": "tcp"}),
    "tcp_pose": ObservationTermCfg(
      func=tcp_pose_b, params={"command_name": "tcp"}, noise=tcp_noise
    ),
    "tcp_error": ObservationTermCfg(
      func=tcp_error_b, params={"command_name": "tcp"}, noise=tcp_noise
    ),
  }
  cfg.observations["actor"].terms.update(tcp_terms)
  cfg.observations["critic"].terms.update(tcp_terms)
  cfg.observations["critic"].terms["payload"] = ObservationTermCfg(
    func=payload_mass, params={"command_name": "tcp"}
  )

  # The robot's height map cuts the arm out of the L1 points as well as the legs (the L1
  # sees the gripper and forearm low in front); the actor's scan does the same.
  scan = cfg.observations["actor"].terms["height_scan"]
  if scan.func is InstantScan:
    cfg.observations["actor"].terms["height_scan"] = replace(
      scan,
      func=ArmCutoutScan,
      params={**scan.params, "arm_bodies": ARM_CUTOUT_BODIES, "arm_tip_site": "z1_tcp", "arm_cutout_radius": 0.10},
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
  # Orientation weighs as much as position, and its wide term still pulls at 2 rad.
  for name, func, std, weight in (
    ("tcp_position", tcp_position_tracking, 0.15, 1.0),
    ("tcp_position_fine", tcp_position_tracking, 0.04, 1.5),
    ("tcp_orientation", tcp_orientation_tracking, 1.5, 1.0),
    ("tcp_orientation_fine", tcp_orientation_tracking, 0.25, 1.5),
  ):
    cfg.rewards[name] = RewardTermCfg(func=func, weight=weight, params={"command_name": "tcp", "std": std})

  # Legs only. Standing is loose (crouching and leaning help the arm reach); walking keeps
  # the plain walk's widths (the loose pose walked low and tripped on small bumps).
  pose = cfg.rewards["pose"]
  pose.weight = 0.5
  pose.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(LEG_JOINTS,))
  pose.params["std_standing"] = {r".*_hip_joint": 0.25, r".*_thigh_joint": 0.5, r".*_calf_joint": 0.7}
  walk_std = {r".*_hip_joint": 0.15, r".*_thigh_joint": 0.35, r".*_calf_joint": 0.5}
  pose.params["std_walking"] = walk_std
  pose.params["std_running"] = walk_std
  # The TCP rewards make stopping pay more than for the plain walk (tall stairs were
  # refused at its -2), so the speed shortfall costs more.
  cfg.rewards["velocity_shortfall"].weight = -5.0
  cfg.rewards["body_orientation_l2"].weight = -0.3
  # Past the bank's steepest lean the body only tips towards the floor (most falls
  # were the base or hips touching down while leaning).
  cfg.rewards["body_lean_excess"] = RewardTermCfg(func=body_lean_excess, weight=-10.0, params={"max_lean": 0.6})
  # Walk at about the plain walk's height (crouching is for reaching, not walking).
  cfg.rewards["walking_height"] = RewardTermCfg(
    func=walking_height_shortfall,
    weight=-20.0,
    params={
      "min_height": 0.30,
      "command_name": "twist",
      "command_threshold": 0.1,
      "tcp_command_name": "tcp",
      "low_target": 0.30,
    },
  )
  # Turning away from the commanded turns costs too (stage 2, with the heading hold).
  if stage == 2:
    cfg.rewards["heading_drift"] = RewardTermCfg(
      func=heading_drift,
      weight=-2.0,
      params={"command_name": "twist", "deadband": 0.1, "leak_time": 4.0, "command_threshold": 0.1},
    )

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
  # Arm actions move its joints 3x as far as leg actions (scale 0.75 vs 0.25), so the
  # shared action_rate_l2 lets arm jitter off lightly; this evens it out. It also taxes
  # exploration noise, so stage 1 only turns it on once the reach is learned (curriculum).
  cfg.rewards["arm_action_rate"] = RewardTermCfg(
    func=action_rate_joints, weight=-0.4, params={"action_name": "joint_pos", "joint_pattern": ARM_JOINTS}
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
  # Curriculum: widen the target bank once the held targets are tracked (whole bank by
  # 8000); stage 1 ramps the arm smoothness cost in late.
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
        "full_by_steps": 8000 * 24,
      },
    )
    # From scratch, a full arm smoothness cost from the start shrinks the arm's exploration
    # and some orientations are never learned: off until 6000, full by 7000.
    if stage == 1:
      cfg.curriculum["arm_smoothing"] = CurriculumTermCfg(
        func=penalty_ramp,
        params={"term_names": ["arm_action_rate"], "start_scale": 0.0, "start_steps": 6000 * 24, "ramp_steps": 1000 * 24},
      )

  ##
  # Terrain: stage 1 on the easiest 35% of stage 2's (steps and waves up to 7 cm), so the
  # gait forms on uneven ground; stage 2 on all of it.
  ##

  if stage == 1:
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    cfg.scene.terrain.terrain_generator.difficulty_range = (0.0, 0.35)

  cfg.viewer.distance = 2.0
  return cfg
