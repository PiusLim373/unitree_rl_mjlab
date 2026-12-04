from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from .commands import TcpPoseCommand

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg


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


def body_lean_excess(
  env: ManagerBasedRlEnv, max_lean: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
  """Squared body tilt beyond ``max_lean`` (rad): lean as far as a target needs, not
  until the body or hips hit the floor."""
  asset: Entity = env.scene[asset_cfg.name]
  tilt = torch.arccos(torch.clamp(-asset.data.projected_gravity_b[:, 2], -1.0, 1.0))
  return torch.square(torch.clamp(tilt - max_lean, min=0.0))


def action_rate_joints(env: ManagerBasedRlEnv, action_name: str, joint_pattern: str) -> torch.Tensor:
  """Squared action change between steps, summed over the matching joints only."""
  term = env.action_manager.get_term(action_name)
  assert len(env.action_manager.active_terms) == 1, "indexes the whole action vector"
  ids = [i for i, n in enumerate(term.target_names) if re.fullmatch(joint_pattern, n)]
  delta = env.action_manager.action[:, ids] - env.action_manager.prev_action[:, ids]
  return torch.sum(torch.square(delta), dim=1)


def walking_height_shortfall(
  env: ManagerBasedRlEnv,
  min_height: float,
  command_name: str,
  command_threshold: float,
  tcp_command_name: str,
  low_target: float,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Body height (m) short of ``min_height`` above the planted feet while walking: walk
  as tall as the plain walk so the shins and chin clear steps. Standing, or with the TCP
  target below ``low_target`` above the floor, the body stays free to crouch."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  walking = (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])) > command_threshold
  tcp: TcpPoseCommand = env.command_manager.get_term(tcp_command_name)
  active = walking & (tcp.cmd_pos[:, 2] >= low_target)
  height = asset.data.root_link_pos_w[:, 2] - tcp.floor_z
  return torch.clamp(min_height - height, min=0.0) * active.float()


class heading_drift:
  """Heading (rad) away from where the commanded turn rates lead, past a deadband, while
  walking. Turn-rate commands (Nav2, joystick) hold no heading, so the body-frame velocity
  terms paid as well for walking along a step as up it: the WBC turned away on stairs.
  The reference integrates the commanded yaw rate and leaks toward the actual heading
  (``leak_time``), so small tracking errors don't add up over an episode."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.ref = torch.zeros(env.num_envs, device=env.device)
    self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.fresh[slice(None) if env_ids is None else env_ids] = True

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    deadband: float,
    leak_time: float,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    heading = asset.data.heading_w
    walking = (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])) > command_threshold
    # The step just taken ran on this command; a fresh episode or a stop starts from here.
    self.ref += command[:, 2] * env.step_dt
    restart = self.fresh | ~walking
    self.ref = torch.where(restart, heading, self.ref)
    self.fresh[:] = False
    drift = wrap_to_pi(heading - self.ref)
    self.ref = wrap_to_pi(self.ref + drift * (env.step_dt / leak_time))
    return torch.clamp(drift.abs() - deadband, min=0.0)
