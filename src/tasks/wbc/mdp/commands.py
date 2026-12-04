"""TCP pose command: smooth moves at a capped speed between reachable targets, in the
heading frame.

The heading frame sits on the floor under the body centre and turns with the body's
yaw (PAKE's frame): walking carries the target along, crouching and leaning do not.
The floor height is the mean height of the feet on the ground, as the real robot's
leg odometry measures it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  matrix_from_quat,
  quat_apply,
  quat_error_magnitude,
  quat_from_angle_axis,
  quat_inv,
  quat_mul,
  subtract_frame_transforms,
  yaw_quat,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


def quat_from_rotvec(v: torch.Tensor) -> torch.Tensor:
  angle = torch.norm(v, dim=-1)
  axis = v / torch.clamp(angle, min=1e-9).unsqueeze(-1)
  axis[angle < 1e-9] = torch.tensor([1.0, 0.0, 0.0], device=v.device)
  return quat_from_angle_axis(angle, axis)


def rot6d(quat: torch.Tensor) -> torch.Tensor:
  """First two columns of the rotation matrix (continuous, unlike quaternions)."""
  return matrix_from_quat(quat)[..., :2].transpose(-1, -2).reshape(*quat.shape[:-1], 6)


class TcpPoseCommand(CommandTerm):
  cfg: TcpPoseCommandCfg

  def __init__(self, cfg: TcpPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.tcp_site = self.robot.find_sites(cfg.site_name)[0][0]
    # Model order, as the feet contact sensor's (and the velocity task's foot terms).
    self.foot_sites = self.robot.find_sites(cfg.foot_sites)[0]
    self.feet: ContactSensor = env.scene[cfg.feet_sensor]

    bank = np.load(cfg.bank_path)
    pos = torch.tensor(bank["tcp_pos"], device=self.device)
    quat = torch.tensor(bank["tcp_quat"], device=self.device)
    clear = ~self._over_body(pos)
    pos, quat = pos[clear], quat[clear]
    self.home_pos = torch.tensor(bank["home_pos"], device=self.device)
    self.home_quat = torch.tensor(bank["home_quat"], device=self.device)
    # Nearest to the home pose first: the reach curriculum samples a growing prefix.
    dist = torch.norm(pos - self.home_pos, dim=1) + cfg.rad_to_m * quat_error_magnitude(
      quat, self.home_quat.expand_as(quat)
    )
    order = torch.argsort(dist)
    self.bank_pos, self.bank_quat = pos[order], quat[order]
    self.reach = cfg.reach

    n = self.num_envs
    self.start_pos = torch.zeros(n, 3, device=self.device)
    self.start_quat = torch.zeros(n, 4, device=self.device)
    self.goal_pos = torch.zeros(n, 3, device=self.device)
    self.goal_quat = torch.zeros(n, 4, device=self.device)
    self.cmd_pos = self.home_pos.repeat(n, 1)
    self.cmd_quat = self.home_quat.repeat(n, 1)
    self.move_time = torch.ones(n, device=self.device)
    self.elapsed = torch.zeros(n, device=self.device)
    self.floor_z = torch.zeros(n, device=self.device)
    self.target_pos_w = torch.zeros(n, 3, device=self.device)
    self.target_quat_w = torch.zeros(n, 4, device=self.device)
    self.target_quat_w[:, 0] = 1.0
    self.steps = torch.zeros(n, device=self.device)
    self.hold_steps = torch.zeros(n, device=self.device)
    # Mean errors while holding a target, over all robots (the reach curriculum's gate).
    self.hold_pos_err = torch.tensor(1.0, device=self.device)
    self.hold_ori_err = torch.tensor(1.0, device=self.device)

    for name in ("pos_err", "ori_err", "hold_pos_err", "hold_ori_err"):
      self.metrics[name] = torch.zeros(n, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """Target pose in the body frame: position (3) and rotation (6)."""
    self._world_targets()
    pos_b, quat_b = subtract_frame_transforms(
      self.robot.data.root_link_pos_w, self.robot.data.root_link_quat_w,
      self.target_pos_w, self.target_quat_w,
    )
    return torch.cat([pos_b, rot6d(quat_b)], dim=1)

  @property
  def tcp_pos_w(self) -> torch.Tensor:
    return self.robot.data.site_pos_w[:, self.tcp_site]

  @property
  def tcp_quat_w(self) -> torch.Tensor:
    return self.robot.data.site_quat_w[:, self.tcp_site]

  @property
  def holding(self) -> torch.Tensor:
    return self.elapsed >= self.move_time

  def errors(self) -> tuple[torch.Tensor, torch.Tensor]:
    self._world_targets()
    pos = torch.norm(self.tcp_pos_w - self.target_pos_w, dim=1)
    ori = quat_error_magnitude(self.tcp_quat_w, self.target_quat_w)
    return pos, ori

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    assert isinstance(env_ids, torch.Tensor)
    # Episodes start at the home pose (the arm's reset pose), on the spawn floor.
    self.cmd_pos[env_ids] = self.home_pos
    self.cmd_quat[env_ids] = self.home_quat
    self.floor_z[env_ids] = self._env.scene.env_origins[env_ids, 2]
    self.steps[env_ids] = 0.0
    self.hold_steps[env_ids] = 0.0
    extras = super().reset(env_ids)
    self._interpolate()
    return extras

  def _update_metrics(self) -> None:
    pos, ori = self.errors()
    self.steps += 1
    self.metrics["pos_err"] += (pos - self.metrics["pos_err"]) / self.steps
    self.metrics["ori_err"] += (ori - self.metrics["ori_err"]) / self.steps
    hold = self.holding
    self.hold_steps += hold.float()
    k = torch.clamp(self.hold_steps, min=1.0)
    self.metrics["hold_pos_err"] += hold * (pos - self.metrics["hold_pos_err"]) / k
    self.metrics["hold_ori_err"] += hold * (ori - self.metrics["hold_ori_err"]) / k
    if hold.any():
      a = self.cfg.gate_smoothing
      self.hold_pos_err = (1 - a) * self.hold_pos_err + a * pos[hold].mean()
      self.hold_ori_err = (1 - a) * self.hold_ori_err + a * ori[hold].mean()

  def _sample_bank(self, env_ids: torch.Tensor) -> torch.Tensor:
    n_bank = self.bank_pos.shape[0]
    k = torch.full((len(env_ids),), max(1, int(self.reach * n_bank)), device=self.device)
    carry = torch.rand(len(env_ids), device=self.device) < self._carry_share(env_ids)
    k[carry] = torch.clamp(k[carry], max=max(1, int(self.cfg.carry_reach * n_bank)))
    return (torch.rand(len(env_ids), device=self.device) * k).long()

  def _carry_share(self, env_ids: torch.Tensor) -> torch.Tensor:
    lo, hi = self.cfg.carry_share
    terrain = self._env.scene.terrain
    levels = getattr(terrain, "terrain_levels", None) if terrain is not None else None
    if levels is None or hi == lo:
      return torch.full((len(env_ids),), lo, device=self.device)
    frac = levels[env_ids].float() / max(1, terrain.max_terrain_level - 1)
    return lo + (hi - lo) * frac

  def _over_body(self, p: torch.Tensor) -> torch.Tensor:
    """Points in the box over the body (heading frame): reaching there means crouching
    under the arm, and the base or hips touch down."""
    hx, hy, top = self.cfg.keep_out
    return (p[..., 0].abs() < hx) & (p[..., 1].abs() < hy) & (p[..., 2] < top)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # The first of a few targets whose straight path stays out of the box over the
    # body; with none, hold the current target.
    n, k = len(env_ids), self.cfg.path_tries
    start = self.cmd_pos[env_ids]
    idx = self._sample_bank(env_ids.repeat_interleave(k)).view(n, k)
    s = torch.linspace(0.0, 1.0, self.cfg.path_points, device=self.device).view(1, 1, -1, 1)
    path = start.view(n, 1, 1, 3) + s * (self.bank_pos[idx] - start.view(n, 1, 3)).unsqueeze(2)
    ok = ~self._over_body(path).any(dim=2)
    pick = idx[torch.arange(n, device=self.device), torch.argmax(ok.int(), dim=1)]
    found = ok.any(dim=1, keepdim=True)
    self.start_pos[env_ids] = start
    self.start_quat[env_ids] = self.cmd_quat[env_ids]
    self.goal_pos[env_ids] = torch.where(found, self.bank_pos[pick], start)
    self.goal_quat[env_ids] = torch.where(found, self.bank_quat[pick], self.cmd_quat[env_ids])
    lo, hi = self.cfg.move_time_range
    move = torch.empty(len(env_ids), device=self.device).uniform_(lo, hi)
    # Long moves take longer (the TCP moves at a bounded speed, as with a joystick).
    dist = torch.norm(self.goal_pos[env_ids] - self.start_pos[env_ids], dim=1)
    angle = quat_error_magnitude(self.start_quat[env_ids], self.goal_quat[env_ids])
    move = torch.maximum(move, torch.maximum(dist / self.cfg.max_speed, angle / self.cfg.max_turn))
    self.move_time[env_ids] = move
    # Stretch the segment so at least a quarter of it holds the target.
    self.time_left[env_ids] = torch.maximum(self.time_left[env_ids], move / 0.75)
    self.elapsed[env_ids] = 0.0

  def _update_command(self) -> None:
    self.elapsed += self._env.step_dt
    self._interpolate()
    self._update_floor()

  def _interpolate(self) -> None:
    s = torch.clamp(self.elapsed / self.move_time, 0.0, 1.0)
    s = (s * s * (3.0 - 2.0 * s)).unsqueeze(1)
    self.cmd_pos = self.start_pos + s * (self.goal_pos - self.start_pos)
    rel = quat_mul(quat_inv(self.start_quat), self.goal_quat)
    self.cmd_quat = quat_mul(self.start_quat, quat_from_rotvec(axis_angle_from_quat(rel) * s))

  def _update_floor(self) -> None:
    """Floor under the robot: mean height of the feet on the ground, smoothed."""
    feet_z = self.robot.data.site_pos_w[:, self.foot_sites, 2] - self.cfg.foot_radius
    down = (self.feet.data.found > 0).float()
    n_down = down.sum(dim=1)
    measured = (feet_z * down).sum(dim=1) / torch.clamp(n_down, min=1.0)
    a = self.cfg.floor_smoothing
    self.floor_z = torch.where(n_down > 0, (1 - a) * self.floor_z + a * measured, self.floor_z)

  def _world_targets(self) -> None:
    """The commanded pose in the world, from the robot's current position and heading
    (recomputed on every read: reset() runs before the reset robot's state is current)."""
    root = self.robot.data.root_link_pos_w
    heading = yaw_quat(self.robot.data.root_link_quat_w)
    origin = torch.stack([root[:, 0], root[:, 1], self.floor_z], dim=1)
    self.target_pos_w = origin + quat_apply(heading, self.cmd_pos)
    self.target_quat_w = quat_mul(heading, self.cmd_quat)

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    self._world_targets()
    for i in visualizer.get_env_indices(self.num_envs):
      visualizer.add_frame(
        self.target_pos_w[i], matrix_from_quat(self.target_quat_w[i]), scale=0.12, axis_radius=0.008,
      )
      visualizer.add_frame(
        self.tcp_pos_w[i], matrix_from_quat(self.tcp_quat_w[i]), scale=0.08, axis_radius=0.005,
        axis_colors=((1.0, 0.6, 0.6), (0.6, 1.0, 0.6), (0.6, 0.6, 1.0)),
      )


@dataclass(kw_only=True)
class TcpPoseCommandCfg(CommandTermCfg):
  """``resampling_time_range`` is a whole segment: the move, then the hold (stretched
  when a move needs longer)."""

  entity_name: str = "robot"
  site_name: str = "z1_tcp"
  bank_path: str = "src/tasks/wbc/data/tcp_bank_go2z1.npz"
  move_time_range: tuple[float, float] = (1.0, 3.0)
  max_speed: float = 0.3
  """Mean TCP speed over a move at most (m/s)."""
  max_turn: float = 1.0
  """Mean TCP turn rate over a move at most (rad/s)."""
  keep_out: tuple[float, float, float] = (0.3, 0.15, 0.5)
  """Box over the body that targets and their paths avoid: half length, half width and
  top height (m, heading frame)."""
  path_tries: int = 8
  path_points: int = 41
  feet_sensor: str = "feet_ground_contact"
  foot_sites: tuple[str, ...] = ("FR", "FL", "RR", "RL")
  foot_radius: float = 0.022
  floor_smoothing: float = 0.2
  reach: float = 0.1
  """Share of the bank (nearest to home first) targets come from; the curriculum grows it."""
  rad_to_m: float = 0.5
  """Orientation weight in the bank's distance from home (m per rad): high, so the first
  targets are near home in angle too."""
  carry_share: tuple[float, float] = (0.0, 0.0)
  """Chance of a carry pose (near home) at the lowest / highest terrain level."""
  carry_reach: float = 0.05
  gate_smoothing: float = 0.01

  def build(self, env: ManagerBasedRlEnv) -> TcpPoseCommand:
    return TcpPoseCommand(self, env)
