"""cmd_vel with a heading hold for turn-rate commands.

A plain turn rate (what Nav2 and the joystick send) holds no heading: on tall steps the
WBC turned away and walked along them at full speed. Here the reference heading follows
the commanded turn rate, and the policy's yaw command is that rate plus a pull back to
the reference, so a turn away shows up as a command to turn back (as with heading
commands). The reference restarts at the current heading at a stop, at a reset and in
heading-command envs. The deploy controller does the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.utils.lab_api.math import wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class HeadingHoldVelocityCommand(UniformVelocityCommand):
  cfg: HeadingHoldVelocityCommandCfg

  def __init__(self, cfg: HeadingHoldVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.turn_rate = torch.zeros(self.num_envs, device=self.device)
    self.ref_heading = torch.zeros(self.num_envs, device=self.device)
    self.restart = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    self.turn_rate[env_ids] = self.vel_command_b[env_ids, 2]
    # A reset (counter 0) restarts the reference once the new state is in (next update).
    self.restart[env_ids] |= self.command_counter[env_ids] == 0

  def _update_command(self) -> None:
    super()._update_command()  # heading control for heading envs, zero for standing ones
    cmd = self.vel_command_b
    heading = self.robot.data.heading_w
    heading_env = self.is_heading_env & self.cfg.heading_command
    moving = (torch.norm(cmd[:, :2], dim=1) + self.turn_rate.abs()) > self.cfg.hold_threshold
    hold = ~heading_env & ~self.is_standing_env & moving
    ref = wrap_to_pi(self.ref_heading + self.turn_rate * self._env.step_dt)
    self.ref_heading = torch.where(hold & ~self.restart, ref, heading)
    self.restart[:] = False
    pull = self.cfg.hold_stiffness * wrap_to_pi(self.ref_heading - heading)
    yaw = torch.clamp(self.turn_rate + pull, -self.cfg.max_ang_vel, self.cfg.max_ang_vel)
    cmd[:, 2] = torch.where(hold, yaw, cmd[:, 2])


@dataclass(kw_only=True)
class HeadingHoldVelocityCommandCfg(UniformVelocityCommandCfg):
  hold_stiffness: float = 0.5
  """rad/s of yaw command per rad off the reference (the heading commands' stiffness)."""
  max_ang_vel: float = 1.0
  """Clip on the yaw command (rate + pull)."""
  hold_threshold: float = 0.1
  """Below this command size (|v_xy| + |turn rate|) the robot is stopped: no hold."""

  def build(self, env: ManagerBasedRlEnv) -> HeadingHoldVelocityCommand:
    return HeadingHoldVelocityCommand(self, env)
