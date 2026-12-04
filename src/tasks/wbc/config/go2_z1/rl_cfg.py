"""RL configuration for the Unitree Go2 + Z1 WBC task."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg


def unitree_go2_z1_wbc_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The Go2 walk's PPO settings, logged under go2_z1_wbc."""
  cfg = unitree_go2_ppo_runner_cfg()
  cfg.experiment_name = "go2_z1_wbc"
  return cfg


def unitree_go2_z1_rough_perceptive_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The Go2 walk's PPO settings, logged under go2_z1_velocity."""
  cfg = unitree_go2_ppo_runner_cfg()
  cfg.experiment_name = "go2_z1_velocity"
  return cfg
