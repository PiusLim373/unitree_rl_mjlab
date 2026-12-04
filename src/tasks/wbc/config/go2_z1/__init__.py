from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner, VelocitySymmetryRunner

from .env_cfgs import unitree_go2_z1_rough_perceptive_env_cfg, unitree_go2_z1_wbc_env_cfg
from .rl_cfg import unitree_go2_z1_rough_perceptive_ppo_runner_cfg, unitree_go2_z1_wbc_ppo_runner_cfg

# Stage 1 (gentle rough) and stage 2 (rough + stairs) of the WBC recipe (scripts/train_wbc.py).
# No mirrored training: the TCP target and the arm have no left-right mapping yet.
register_mjlab_task(
  task_id="Unitree-Go2-Z1-WBC-Gentle",
  env_cfg=unitree_go2_z1_wbc_env_cfg(stage=1),
  play_env_cfg=unitree_go2_z1_wbc_env_cfg(stage=1, play=True),
  rl_cfg=unitree_go2_z1_wbc_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Unitree-Go2-Z1-WBC-Rough",
  env_cfg=unitree_go2_z1_wbc_env_cfg(stage=2),
  play_env_cfg=unitree_go2_z1_wbc_env_cfg(stage=2, play=True),
  rl_cfg=unitree_go2_z1_wbc_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Rough-Perceptive walk on the Go2 + Z1 body, arm held at home (mirrored like the plain walk).
# Run perception_v3_with_arm = the walk mode while the arm is not in use.
register_mjlab_task(
  task_id="Unitree-Go2-Z1-Rough-Perceptive",
  env_cfg=unitree_go2_z1_rough_perceptive_env_cfg(),
  play_env_cfg=unitree_go2_z1_rough_perceptive_env_cfg(play=True),
  rl_cfg=unitree_go2_z1_rough_perceptive_ppo_runner_cfg(),
  runner_cls=VelocitySymmetryRunner,
)
