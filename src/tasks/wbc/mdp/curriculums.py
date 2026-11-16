from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .commands import TcpPoseCommand

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def tcp_reach(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  max_pos_err: float,
  max_ori_err: float,
  step: float,
  interval_steps: int,
  full_by_steps: int,
) -> dict[str, torch.Tensor]:
  """Widen the share of the target bank by ``step`` whenever the held targets are
  tracked within both errors (all robots, smoothed), at most once per interval. It also
  grows linearly to the whole bank by ``full_by_steps``, so a stalled gate can't hold
  the run near home."""
  del env_ids  # Unused.
  term: TcpPoseCommand = env.command_manager.get_term(command_name)
  last = getattr(term, "reach_changed_at", 0)
  good = term.hold_pos_err < max_pos_err and term.hold_ori_err < max_ori_err
  if term.reach < 1.0 and good and env.common_step_counter - last >= interval_steps:
    term.reach = min(1.0, term.reach + step)
    term.reach_changed_at = env.common_step_counter
  start = term.cfg.reach
  floor = start + (1.0 - start) * min(1.0, env.common_step_counter / full_by_steps)
  term.reach = max(term.reach, floor)
  return {
    "reach": torch.tensor(term.reach),
    "hold_pos_err": term.hold_pos_err,
    "hold_ori_err": term.hold_ori_err,
  }
