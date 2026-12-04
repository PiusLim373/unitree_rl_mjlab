"""The WBC's height scan: the instant L1 scan with the arm cut out as well as the legs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from src.tasks.velocity.mdp.instant_scan import InstantScan

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["ArmCutoutScan"]


def _near_segments(pts: torch.Tensor, a: torch.Tensor, b: torch.Tensor, radius: float) -> torch.Tensor:
  """(envs, points): within radius of a segment a -> b (envs, segments, 3)."""
  a, ab = a.unsqueeze(1), (b - a).unsqueeze(1)
  ap = pts.unsqueeze(2) - a
  u = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-9)).clamp(0, 1)
  return ((ap - u.unsqueeze(-1) * ab).norm(dim=-1) < radius).any(-1)


class ArmCutoutScan(InstantScan):
  """InstantScan whose self-filter also drops L1 points near the arm.

  The L1 sees the gripper and forearm when the arm reaches low in front, so the robot's
  height map cuts them out like the legs (else they read as ground). That also cuts the
  ground right under a gripper near the floor, as here. The arm is the segments through
  arm_bodies (their origins) to arm_tip_site, within arm_cutout_radius.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    p = cfg.params
    self.arm_ids, _ = self.robot.find_bodies(p["arm_bodies"], preserve_order=True)
    self.arm_tip_ids, _ = self.robot.find_sites((p["arm_tip_site"],), preserve_order=True)
    self.arm_radius = float(p["arm_cutout_radius"])

  def _near_legs(self, pts: torch.Tensor) -> torch.Tensor:
    """(envs, points): within the cutout of a leg or of the arm."""
    d = self.robot.data
    chain = torch.cat([d.body_link_pos_w[:, self.arm_ids], d.site_pos_w[:, self.arm_tip_ids]], 1)
    near_arm = _near_segments(pts, chain[:, :-1], chain[:, 1:], self.arm_radius)
    return super()._near_legs(pts) | near_arm
