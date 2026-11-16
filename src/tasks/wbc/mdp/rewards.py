from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .commands import TcpPoseCommand

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def tcp_position_tracking(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
  term: TcpPoseCommand = env.command_manager.get_term(command_name)
  pos, _ = term.errors()
  return torch.exp(-torch.square(pos / std))


def tcp_orientation_tracking(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
  term: TcpPoseCommand = env.command_manager.get_term(command_name)
  _, ori = term.errors()
  return torch.exp(-torch.square(ori / std))


def feet_motion_standing(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Foot speed (m/s, summed) at zero cmd_vel: reach by leaning and crouching, not by
  stepping. Unlike stand_still it leaves the leg joints free."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  standing = (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])) <= command_threshold
  speed = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids], dim=-1).sum(dim=1)
  return speed * standing.float()
