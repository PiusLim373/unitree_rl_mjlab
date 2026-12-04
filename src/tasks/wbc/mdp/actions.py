"""Actions for the Go2 + Z1 tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["HoldJointPositionActionCfg"]


class HoldJointPositionAction(JointPositionAction):
  """Holds its joints at the default pose; takes no policy actions.

  PD to the default pose plus the bias force (gravity, Coriolis) as feed-forward, as
  the Z1's own controller compensates gravity (PD alone sags ~0.2 rad at the elbow).
  """

  def __init__(self, cfg: HoldJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._processed_actions = self._offset
    self._v_adr = self._entity.data.indexing.joint_v_adr[self._target_ids]

  @property
  def action_dim(self) -> int:
    return 0

  def process_actions(self, actions: torch.Tensor) -> None:
    self._processed_actions = self._offset

  def apply_actions(self) -> None:
    super().apply_actions()
    bias = self._entity.data.data.qfrc_bias[:, self._v_adr]
    self._entity.set_joint_effort_target(bias, joint_ids=self._target_ids)


@dataclass(kw_only=True)
class HoldJointPositionActionCfg(JointPositionActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> HoldJointPositionAction:
    return HoldJointPositionAction(self, env)
