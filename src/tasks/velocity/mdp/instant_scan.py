"""Height scan as the robot's instant L1 scan gives it: only what the LiDAR saw in the last 0.2 s.

The real scan keeps no map: each of the 187 points is seen if L1 points landed on it within the
window, else it is filled (nearest seen point, else the ground under the planted feet). The L1
sits under the chin, so the robot's own legs hide parts of the strip under the body and most of
the ground behind it.

In sim, one line-of-sight ray per scan point runs from the L1 to where the terrain scan hit the
ground; the robot's legs and the terrain can block it. A visible point is also only hit with a
per-point chance each step (the L1's patchy pattern), calibrated so the coverage matches the
robot's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import warp as wp

from mjlab.sensor import RayCastSensor, RayCastSensorCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["L1_AXIS", "L1_HIT_PROB", "L1_OFFSET", "InstantScan", "LineOfSightSensor", "LineOfSightSensorCfg"]

# L1 origin in base_link and the axis of its dome-shaped field of view (the robot's URDF: the
# L1 is turned 165 deg about y, looking down and a little forward).
L1_OFFSET = (0.28216, 0.0, -0.02467)
L1_AXIS = (0.2588, 0.0, -0.9659)
FOOT_RADIUS = 0.022

# Chance per step that the L1 puts a point on a visible scan point (rows y -0.5 .. 0.5, x -0.8 .. 0.8),
# fitted so the sim's 0.2 s coverage while walking matches the robot's (both stairs bags).
L1_HIT_PROB = (
  0.000, 0.002, 0.006, 0.016, 0.029, 0.035, 0.045, 0.068, 0.090, 0.097, 0.108, 0.103, 0.097, 0.077, 0.069, 0.047, 0.030,
  0.000, 0.000, 0.002, 0.007, 0.029, 0.051, 0.055, 0.079, 0.115, 0.144, 0.161, 0.166, 0.152, 0.125, 0.086, 0.062, 0.043,
  0.001, 0.001, 0.004, 0.012, 0.019, 0.042, 0.094, 0.103, 0.148, 0.192, 0.238, 0.237, 0.233, 0.194, 0.138, 0.086, 0.054,
  0.001, 0.003, 0.005, 0.021, 0.043, 0.058, 0.068, 0.107, 0.226, 0.278, 0.526, 0.393, 0.307, 0.256, 0.188, 0.115, 0.070,
  0.002, 0.001, 0.004, 0.021, 0.037, 0.056, 0.059, 0.169, 0.205, 0.182, 0.275, 0.400, 0.377, 0.351, 0.221, 0.136, 0.073,
  0.002, 0.002, 0.006, 0.022, 0.046, 0.070, 0.101, 0.183, 0.261, 0.355, 0.362, 0.566, 0.491, 0.409, 0.236, 0.141, 0.075,
  0.001, 0.002, 0.005, 0.017, 0.038, 0.055, 0.069, 0.184, 0.213, 0.251, 0.379, 0.562, 0.438, 0.340, 0.220, 0.132, 0.074,
  0.002, 0.003, 0.010, 0.028, 0.048, 0.067, 0.085, 0.129, 0.212, 0.304, 0.487, 0.433, 0.416, 0.325, 0.198, 0.101, 0.060,
  0.003, 0.005, 0.010, 0.015, 0.021, 0.062, 0.106, 0.131, 0.183, 0.248, 0.258, 0.309, 0.290, 0.234, 0.150, 0.091, 0.056,
  0.005, 0.002, 0.005, 0.014, 0.056, 0.070, 0.076, 0.098, 0.138, 0.169, 0.195, 0.196, 0.184, 0.159, 0.110, 0.078, 0.046,
  0.005, 0.010, 0.032, 0.050, 0.043, 0.053, 0.065, 0.072, 0.108, 0.123, 0.134, 0.133, 0.120, 0.105, 0.088, 0.058, 0.037,
)


@dataclass(kw_only=True)
class LineOfSightSensorCfg(RayCastSensorCfg):
  """Rays from origin_offset (in the frame) to the hit points of target_sensor's rays.

  Use the target's ray pattern so the ray count matches. The targets are the target sensor's
  latest hits, one step old: the scene casts all rays together.
  """

  target_sensor: str = "terrain_scan"
  origin_offset: tuple[float, float, float] = L1_OFFSET
  axis: tuple[float, float, float] = L1_AXIS
  fov_half_angle: float = 90.0  # deg from the axis: the L1 sees a hemisphere
  start_offset: float = 0.02   # m from the origin, clear of the LiDAR's own housing
  tolerance: float = 0.03      # m short of the target that still counts as reaching it

  def build(self) -> LineOfSightSensor:
    return LineOfSightSensor(self)


class LineOfSightSensor(RayCastSensor):
  """visible: (envs, rays), True where nothing blocks the line to the target's hit point."""

  def __init__(self, cfg: LineOfSightSensorCfg) -> None:
    super().__init__(cfg)
    self.cfg: LineOfSightSensorCfg = cfg
    self.target: RayCastSensor | None = None   # set by the scan term
    self.visible: torch.Tensor | None = None

  def prepare_rays(self) -> None:
    super().prepare_rays()   # frame pose cache; directions replaced below
    if self.target is None or self.target._hit_pos_w is None:
      return
    frame_pos, frame_mat = self._cached_frame_pos, self._cached_frame_mat
    num_envs = frame_pos.shape[0]
    offset = torch.tensor(self.cfg.origin_offset, device=frame_pos.device)
    origin = frame_pos + torch.einsum("bij,j->bi", frame_mat, offset)
    d = self.target._hit_pos_w - origin.unsqueeze(1)
    length = d.norm(dim=-1).clamp(min=1e-4)
    vec = d / length.unsqueeze(-1)
    pnt = origin.unsqueeze(1) + vec * self.cfg.start_offset
    wp.to_torch(self._ray_pnt).view(num_envs, self._num_rays, 3).copy_(pnt)
    wp.to_torch(self._ray_vec).view(num_envs, self._num_rays, 3).copy_(vec)
    self._cached_world_origins, self._cached_world_rays = pnt, vec
    self._target_length = length - self.cfg.start_offset
    axis = torch.einsum("bij,j->bi", frame_mat, torch.tensor(self.cfg.axis, device=frame_pos.device))
    in_fov = (vec * axis.unsqueeze(1)).sum(-1) >= math.cos(math.radians(self.cfg.fov_half_angle))
    self._target_ok = (self.target._distances >= 0) & in_fov

  def postprocess_rays(self) -> None:
    super().postprocess_rays()
    if self.target is None or not hasattr(self, "_target_length"):
      return
    dist = self._distances
    reached = (dist < 0) | (dist >= self._target_length - self.cfg.tolerance)
    self.visible = self._target_ok & reached


class InstantScan:
  """Observation term: base_link height above the ground at the scan points, instant-scan style.

  A point is seen if visible, clear of the legs (the robot drops L1 points within
  self_filter_radius of a leg) and hit (chance hit_prob per step) within the last window_steps.
  Seen points read the true height plus motion noise (the window's odometry error grows with
  speed). Unseen points take a seen 4-neighbour, else a seen diagonal (both within 15 cm, as the
  robot's fill; the highest ground on a tie), else base height above the planted feet.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self.scan = env.scene[p["sensor_name"]]
    self.los = env.scene[p["los_sensor_name"]]
    self.los.target = self.scan
    self.contact = env.scene[p["contact_sensor_name"]]
    self.robot = env.scene[p.get("asset_name", "robot")]
    self.site_ids, _ = self.robot.find_sites(p["foot_site_names"], preserve_order=True)
    legs = p["foot_site_names"]
    self.thigh_ids, _ = self.robot.find_bodies([f"{f}_thigh" for f in legs], preserve_order=True)
    self.calf_ids, _ = self.robot.find_bodies([f"{f}_calf" for f in legs], preserve_order=True)
    self.self_filter_radius = float(p.get("self_filter_radius", 0.08))
    self.nx, self.ny = p.get("grid", (17, 11))
    n = self.nx * self.ny
    self.window = int(p.get("window_steps", 10))
    hit = p.get("hit_prob", 1.0)
    self.hit_prob = torch.as_tensor(hit, dtype=torch.float, device=env.device).expand(n).clone()
    self.motion_noise = float(p.get("motion_noise", 0.0))
    self.hist = torch.ones(env.num_envs, self.window, n, dtype=torch.bool, device=env.device)
    self.step = 0
    self.feet_floor = torch.full((env.num_envs,), 0.3, device=env.device)
    self.seen = torch.ones(env.num_envs, n, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.hist[ids] = True   # a fresh episode starts with a full window, like a running robot

  def _near_legs(self, pts: torch.Tensor) -> torch.Tensor:
    """(envs, points): within self_filter_radius of a thigh (hip to knee) or calf (knee to foot)."""
    d = self.robot.data
    hip, knee = d.body_link_pos_w[:, self.thigh_ids], d.body_link_pos_w[:, self.calf_ids]
    foot = d.site_pos_w[:, self.site_ids]
    a = torch.cat([hip, knee], 1).unsqueeze(1)   # (envs, 1, 8 segments, 3)
    b = torch.cat([knee, foot], 1).unsqueeze(1)
    ab = b - a
    ap = pts.unsqueeze(2) - a
    u = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-9)).clamp(0, 1)
    dist = (ap - u.unsqueeze(-1) * ab).norm(dim=-1)
    return (dist < self.self_filter_radius).any(-1)

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    data = self.scan.data
    true_h = data.pos_w[:, 2:3] - data.hit_pos_w[..., 2]
    vis = self.los.visible
    if vis is not None and self.self_filter_radius > 0.0:
      vis = vis & ~self._near_legs(data.hit_pos_w)
    if vis is not None:
      hit = torch.rand_like(true_h) < self.hit_prob
      self.hist[:, self.step % self.window] = vis & hit
      self.step += 1
    seen = self.hist.any(dim=1) & (data.distances >= 0)
    self.seen = seen

    h = true_h
    if self.motion_noise > 0.0:
      speed = self.robot.data.root_link_lin_vel_b[:, :2].norm(dim=-1, keepdim=True)
      h = h + torch.randn_like(h) * self.motion_noise * speed.clamp(max=1.5)

    # Base height above the planted feet (lowest foot if none is down).
    feet_z = self.robot.data.site_pos_w[:, self.site_ids, 2] - FOOT_RADIUS
    down = self.contact.data.found > 0
    planted = torch.where(down, feet_z, 0.0).sum(1) / down.sum(1).clamp(min=1)
    ground = torch.where(down.any(1), planted, feet_z.min(1).values)
    self.feet_floor = data.pos_w[:, 2] - ground

    b = h.shape[0]
    grid = h.view(b, self.ny, self.nx)
    s = seen.view(b, self.ny, self.nx)
    # Highest ground = smallest height below the base.
    v = torch.where(s, grid, torch.full_like(grid, torch.inf))
    pad = torch.nn.functional.pad(v, (1, 1, 1, 1), value=torch.inf)
    near = [pad[:, 1 + dy:1 + dy + self.ny, 1 + dx:1 + dx + self.nx] for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    diag = [pad[:, 1 + dy:1 + dy + self.ny, 1 + dx:1 + dx + self.nx] for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    n4 = torch.stack(near).min(0).values
    nd = torch.stack(diag).min(0).values
    floor = self.feet_floor.view(b, 1, 1).expand_as(grid)
    fill = torch.where(torch.isfinite(n4), n4, torch.where(torch.isfinite(nd), nd, floor))
    return torch.where(s, grid, fill).reshape(b, -1)
