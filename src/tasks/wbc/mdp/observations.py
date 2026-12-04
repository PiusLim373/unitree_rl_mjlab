from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
  subtract_frame_transforms,
)

from .commands import TcpPoseCommand, rot6d

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def tcp_pose_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Current TCP pose in the body frame: position (3) and rotation (6). On the robot
  this is the arm's forward kinematics."""
  term: TcpPoseCommand = env.command_manager.get_term(command_name)
  pos_b, quat_b = subtract_frame_transforms(
    term.robot.data.root_link_pos_w, term.robot.data.root_link_quat_w, term.tcp_pos_w, term.tcp_quat_w
  )
  return torch.cat([pos_b, rot6d(quat_b)], dim=1)


def tcp_error_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """TCP to target in the body frame: position offset (3) and rotation vector (3)."""
  term: TcpPoseCommand = env.command_manager.get_term(command_name)
  term._world_targets()
  root_quat = term.robot.data.root_link_quat_w
  pos = quat_apply_inverse(root_quat, term.target_pos_w - term.tcp_pos_w)
  rot = axis_angle_from_quat(quat_mul(term.target_quat_w, quat_inv(term.tcp_quat_w)))
  return torch.cat([pos, quat_apply_inverse(root_quat, rot)], dim=1)


def payload_mass(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Mass held at the TCP (kg), for the critic."""
  term: TcpPoseCommand = env.command_manager.get_term(command_name)
  body = term.robot.find_bodies("z1_payload")[0][0]
  return env.sim.model.body_mass[:, term.robot.indexing.body_ids[body]].unsqueeze(1)
