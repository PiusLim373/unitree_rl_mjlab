"""Unitree Go2 + Z1 WBC environment configurations."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import EventTermCfg

from src.assets.robots import get_go2_z1_robot_cfg
from src.tasks.velocity.config.go2.env_cfgs import unitree_go2_rough_perceptive_env_cfg
from src.tasks.wbc.mdp import HoldJointPositionActionCfg
from src.tasks.wbc.wbc_env_cfg import ARM_JOINTS, LEG_JOINTS, to_wbc_env_cfg


def unitree_go2_z1_wbc_env_cfg(stage: int = 1, play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 1 on the easiest part of Rough-Perceptive's terrain, stage 2 on all of it and its stairs."""
  return to_wbc_env_cfg(unitree_go2_rough_perceptive_env_cfg(play=play), stage=stage, play=play)


def unitree_go2_z1_rough_perceptive_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Rough-Perceptive's walk, unchanged, on the Go2 + Z1 body (walk mode while the arm is idle).

  The arm is held at home by its own PD (no policy output), with the WBC's 0-1 kg in
  the gripper. The policy sees and moves the legs only, as the plain walk does.
  """
  cfg = unitree_go2_rough_perceptive_env_cfg(play=play)
  cfg.scene.entities = {"robot": get_go2_z1_robot_cfg()}

  def legs() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=(LEG_JOINTS,))

  cfg.actions["joint_pos"].actuator_names = (LEG_JOINTS,)
  cfg.actions["arm_hold"] = HoldJointPositionActionCfg(entity_name="robot", actuator_names=(ARM_JOINTS,))
  for group in ("actor", "critic"):
    for name in ("joint_pos", "joint_vel"):
      term = cfg.observations[group].terms[name]
      term.params = {**term.params, "asset_cfg": legs()}
  for name in ("pose", "stand_still", "joint_acc_l2", "joint_pos_limits"):
    term = cfg.rewards[name]
    term.params = {**term.params, "asset_cfg": legs()}

  cfg.events["payload"] = EventTermCfg(
    func=dr.body_mass,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("z1_payload",)),
      "operation": "abs",
      "ranges": (0.001, 1.0),
    },
  )
  return cfg
