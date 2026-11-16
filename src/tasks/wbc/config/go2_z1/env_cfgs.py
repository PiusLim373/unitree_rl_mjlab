"""Unitree Go2 + Z1 WBC environment configurations."""

from mjlab.envs import ManagerBasedRlEnvCfg

from src.tasks.velocity.config.go2.env_cfgs import unitree_go2_rough_perceptive_env_cfg
from src.tasks.wbc.wbc_env_cfg import to_wbc_env_cfg


def unitree_go2_z1_wbc_env_cfg(stage: int = 1, play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 1 on flat ground, stage 2 on Rough-Perceptive's terrain and stairs."""
  return to_wbc_env_cfg(unitree_go2_rough_perceptive_env_cfg(play=play), stage=stage, play=play)
