"""Extra sub-terrains for the perceptive Go2: stairs with a tread depth per tile, and wedge blocks."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from mjlab.terrains.primitive_terrains import (
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane

# Tread depths and how often each is drawn: 25 cm (Singapore building code minimum) to 45 cm,
# weighted to the 40 cm of the real test stairs.
TREADS = (0.25, 0.30, 0.35, 0.40, 0.45)
TREAD_WEIGHTS = (0.10, 0.15, 0.20, 0.40, 0.15)


def _pick_tread(rng: np.random.Generator, treads, weights) -> float:
  p = np.asarray(weights, dtype=float)
  return float(rng.choice(np.asarray(treads), p=p / p.sum()))


@dataclass(kw_only=True)
class VariableTreadPyramidStairsCfg(BoxPyramidStairsTerrainCfg):
  """Pyramid stairs up, one tread depth per tile drawn from treads."""

  step_width: float = TREADS[0]   # replaced per tile
  treads: tuple[float, ...] = TREADS
  tread_weights: tuple[float, ...] = TREAD_WEIGHTS

  def function(self, difficulty, spec, rng):
    tile = replace(self, step_width=_pick_tread(rng, self.treads, self.tread_weights))
    return BoxPyramidStairsTerrainCfg.function(tile, difficulty, spec, rng)


@dataclass(kw_only=True)
class VariableTreadInvertedPyramidStairsCfg(BoxInvertedPyramidStairsTerrainCfg):
  """Pyramid stairs down (a pit), one tread depth per tile drawn from treads."""

  step_width: float = TREADS[0]   # replaced per tile
  treads: tuple[float, ...] = TREADS
  tread_weights: tuple[float, ...] = TREAD_WEIGHTS

  def function(self, difficulty, spec, rng):
    tile = replace(self, step_width=_pick_tread(rng, self.treads, self.tread_weights))
    return BoxInvertedPyramidStairsTerrainCfg.function(tile, difficulty, spec, rng)


_wedge_ids = itertools.count()


@dataclass(kw_only=True)
class WedgeBlocksTerrainCfg(SubTerrainCfg):
  """A field of block-sized cells around a flat spawn square, like the real wedge blocks.

  Each cell is a wedge (a block cut on the diagonal: 0 at one edge, full height at the other,
  vertical back and sides) facing one of four ways, a full block, or empty floor. Neighbours
  make ramps, cliffs and steps in every direction. Height grows with difficulty.
  """

  block_size: float = 0.6
  height_range: tuple[float, float] = (0.04, 0.20)
  platform_width: float = 2.0
  border_width: float = 0.2
  wedge_prob: float = 0.6
  block_prob: float = 0.15   # the rest is empty floor

  def function(self, difficulty, spec, rng):
    height = self.height_range[0] + difficulty * (self.height_range[1] - self.height_range[0])
    body = spec.body("terrain")
    geoms = [TerrainGeometry(geom=make_plane(body, self.size, 0.0, center_zero=False)[0])]

    b, h = self.block_size, height
    mesh = spec.add_mesh(name=f"wedge_block_{next(_wedge_ids)}")
    # Rising along +x, from 0 at -b/2 to h at +b/2.
    mesh.uservert = [
      -b / 2, -b / 2, 0.0, b / 2, -b / 2, 0.0, b / 2, -b / 2, h,
      -b / 2, b / 2, 0.0, b / 2, b / 2, 0.0, b / 2, b / 2, h,
    ]

    cx, cy = self.size[0] / 2, self.size[1] / 2
    nx = int((self.size[0] - 2 * self.border_width) // b)
    ny = int((self.size[1] - 2 * self.border_width) // b)
    x0, y0 = cx - nx * b / 2, cy - ny * b / 2
    half = self.platform_width / 2
    for i in range(nx):
      for j in range(ny):
        px, py = x0 + (i + 0.5) * b, y0 + (j + 0.5) * b
        if abs(px - cx) < half + b / 2 and abs(py - cy) < half + b / 2:
          continue   # the spawn square stays flat
        u = rng.random()
        if u < self.wedge_prob:
          a = int(rng.integers(0, 4)) * math.pi / 4   # half of k * 90 deg
          g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, pos=(px, py, 0.0),
            quat=(math.cos(a), 0.0, 0.0, math.sin(a)))
        elif u < self.wedge_prob + self.block_prob:
          g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=(b / 2, b / 2, h / 2), pos=(px, py, h / 2))
        else:
          continue
        geoms.append(TerrainGeometry(geom=g))
    return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)
