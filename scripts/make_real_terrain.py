"""Script to generate the Sim2Sim models of the real test terrain (recorded 2026-11-17 in
robot_logs/terrain_bags/): the stairs, the 20 deg ramp, the wedge blocks and the grass mound.

Writes src/assets/robots/unitree_go2/xmls/real_terrain.xml, which scene_go2_terrain_targets.xml
includes: four lanes beside the old test terrain, each starting at x = 1.5 like the others,
robot facing +x. Edit the sizes below and re-run, never the XML.

--test-dir also writes one scene per terrain (t_real_<name>.xml, which include the scene_go2.xml
in that folder) with the robot spawn where the real run started, for scripted Sim2Sim tests.

Sizes: the user's (stair rise and count, ramp angle and run, block size) or measured from the
LiDAR (stair tread, widths, the mound).

Run from the repo root:
  python scripts/make_real_terrain.py
  python scripts/make_real_terrain.py --test-dir <folder with scene_go2.xml and assets/>
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

XMLS = Path("src/assets/robots/unitree_go2/xmls")

# Stairs: 4 x 15 cm, a long flat top, then the same stairs down.
STAIR_RISE, STAIR_COUNT, STAIR_TREAD, STAIR_WIDTH, STAIR_TOP = 0.15, 4, 0.40, 1.5, 3.0
# Ramp: 20 deg over 1.65 m of floor (0.60 m up), a long flat top, then the same ramp down.
RAMP_ANGLE, RAMP_RUN, RAMP_WIDTH, RAMP_TOP = 20.0, 1.65, 1.6, 3.0
# Blocks: 60 x 60 x 16 cm cubes cut on the diagonal (15 deg wedges), laid on a grid of 60 cm cells,
# each turned a random multiple of 90 deg: ramps, ridges, valleys and 16 cm cliffs.
BLOCK, BLOCK_HEIGHT, BLOCK_ROWS, BLOCK_COLS, BLOCK_SEED = 0.60, 0.16, 4, 3, 0
# Grass mound: turf over a long mound with sloped sides and ends, small bumps on top.
MOUND_HEIGHT, MOUND_TOP_WIDTH, MOUND_TOP_LENGTH, MOUND_SIDE, MOUND_END = 0.10, 1.4, 4.0, 0.6, 0.9
TURF, TURF_MARGIN, BUMP, BUMP_SCALE, CELL, MOUND_SEED = 0.02, 0.2, 0.01, 0.15, 0.05, 0

# Lanes in scene_go2_terrain_targets.xml (y), beside the old terrain's (+2.5 ... -5.0).
LANES = {"stairs": -8.0, "ramp": -11.0, "blocks": -14.0, "mound": -17.0}
START_X = 1.5
# Test scenes: how far ahead of the spawn the terrain starts, as in the real runs.
REAL_START = {"stairs": 0.65, "ramp": 0.66, "blocks": 1.15, "mound": 0.9}

GRAY, WHITE, LIGHT, GREEN = "0.55 0.55 0.55 1", "0.85 0.85 0.82 1", "0.75 0.75 0.72 1", "0.25 0.55 0.25 1"


@dataclass(frozen=True)
class Config:
  output: str = str(XMLS / "real_terrain.xml")
  """Include file for scene_go2_terrain_targets.xml."""
  test_dir: str | None = None
  """Also write one test scene per terrain here."""


def box(name, x0, x1, y, w, z1, rgba):
  """Box from the floor to z1, from x0 to x1, centred on y."""
  return (f'    <geom name="{name}" type="box" pos="{(x0 + x1) / 2:.4f} {y:.4f} {z1 / 2:.4f}" '
          f'size="{(x1 - x0) / 2:.4f} {w / 2:.4f} {z1 / 2:.4f}" rgba="{rgba}"/>')


def wedge_mesh(name, length, width, height):
  """Wedge rising along +x from 0 at x = -length/2 to height at +length/2, vertical back and sides."""
  lx, wy = length / 2, width / 2
  v = [(-lx, -wy, 0), (lx, -wy, 0), (lx, -wy, height), (-lx, wy, 0), (lx, wy, 0), (lx, wy, height)]
  return f'    <mesh name="{name}" vertex="{" ".join(f"{c:.4f}" for p in v for c in p)}"/>'


def stairs(x0, y, prefix):
  # Stacked boxes, each one tread shorter at both ends: up, flat top, down.
  x1 = x0 + 2 * (STAIR_COUNT - 1) * STAIR_TREAD + STAIR_TOP
  return [box(f"{prefix}stairs_step{k + 1}", x0 + k * STAIR_TREAD, x1 - k * STAIR_TREAD, y, STAIR_WIDTH,
              (k + 1) * STAIR_RISE, GRAY) for k in range(STAIR_COUNT)], []


def ramp(x0, y, prefix):
  rise = RAMP_RUN * math.tan(math.radians(RAMP_ANGLE))
  top_end = x0 + RAMP_RUN + RAMP_TOP
  seam = 0.001   # each ramp reaches 1 mm into the top, so no ray slips between them
  assets = [wedge_mesh(f"{prefix}ramp_wedge", RAMP_RUN, RAMP_WIDTH, rise)]
  geoms = [f'    <geom name="{prefix}ramp_up" type="mesh" mesh="{prefix}ramp_wedge" '
           f'pos="{x0 + RAMP_RUN / 2 + seam:.4f} {y:.4f} 0" rgba="{WHITE}"/>',
           box(f"{prefix}ramp_top", x0 + RAMP_RUN, top_end, y, RAMP_WIDTH, rise, WHITE),
           f'    <geom name="{prefix}ramp_down" type="mesh" mesh="{prefix}ramp_wedge" '
           f'pos="{top_end + RAMP_RUN / 2 - seam:.4f} {y:.4f} 0" quat="0 0 0 1" rgba="{WHITE}"/>']
  return geoms, assets


def block_yaws():
  return np.random.default_rng(BLOCK_SEED).integers(0, 4, size=(BLOCK_ROWS, BLOCK_COLS))


def blocks(x0, y, prefix):
  assets = [wedge_mesh(f"{prefix}block_wedge", BLOCK, BLOCK, BLOCK_HEIGHT)]
  geoms = []
  for i, row in enumerate(block_yaws()):
    for j, k in enumerate(row):
      cx = x0 + (i + 0.5) * BLOCK
      cy = y + (j - (BLOCK_COLS - 1) / 2) * BLOCK
      a = k * math.pi / 4   # half of k * 90 deg
      geoms.append(f'    <geom name="{prefix}block_{i}_{j}" type="mesh" mesh="{prefix}block_wedge" '
                   f'pos="{cx:.4f} {cy:.4f} 0" quat="{math.cos(a):.6f} 0 0 {math.sin(a):.6f}" '
                   f'rgba="{WHITE if (i + j) % 2 else LIGHT}"/>')
  return geoms, assets


def block_layout():
  """The wedges' uphill direction per cell, as the robot sees them walking in (+x up the page)."""
  arrow = {0: "^", 1: "<", 2: "v", 3: ">"}   # +x, +y (left), -x, -y (right)
  return [" ".join(arrow[k] for k in row[::-1]) for row in block_yaws()[::-1]]


def mound_heights():
  """Turf heights (m) on a CELL grid, rows along x, columns along y; and the grid's half sizes."""
  half_w = MOUND_TOP_WIDTH / 2 + MOUND_SIDE + TURF_MARGIN
  half_l = MOUND_TOP_LENGTH / 2 + MOUND_END + TURF_MARGIN
  xs = np.arange(-half_l, half_l + CELL / 2, CELL)
  ys = np.arange(-half_w, half_w + CELL / 2, CELL)
  X, Y = np.meshgrid(xs, ys, indexing="ij")
  # Rises over MOUND_SIDE (across) and MOUND_END (along) to a flat top, smoothly.
  across = np.clip((MOUND_TOP_WIDTH / 2 + MOUND_SIDE - np.abs(Y)) / MOUND_SIDE, 0, 1)
  along = np.clip((MOUND_TOP_LENGTH / 2 + MOUND_END - np.abs(X)) / MOUND_END, 0, 1)
  shape = np.minimum(across, along)
  shape = shape * shape * (3 - 2 * shape)
  rng = np.random.default_rng(MOUND_SEED)
  noise = rng.standard_normal(X.shape)
  k = max(1, int(round(BUMP_SCALE / CELL)))
  kernel = np.exp(-0.5 * (np.arange(-2 * k, 2 * k + 1) / k) ** 2)
  for axis in (0, 1):
    noise = np.apply_along_axis(lambda v: np.convolve(v, kernel / kernel.sum(), mode="same"), axis, noise)
  noise *= BUMP / noise.std()
  return TURF + MOUND_HEIGHT * shape + noise * shape, half_l, half_w


def mound(x0, y, prefix):
  h, half_l, half_w = mound_heights()
  low, span = h.min(), h.max() - h.min()
  # MuJoCo hfield rows run along y and columns along x, so store the transpose.
  elev = ((h - low) / span).T
  assets = [f'    <hfield name="{prefix}mound" nrow="{elev.shape[0]}" ncol="{elev.shape[1]}" '
            f'size="{half_l:.4f} {half_w:.4f} {span:.4f} 0.05" elevation="'
            + " ".join(f"{v:.4f}" for v in elev.ravel()) + '"/>']
  geoms = [f'    <geom name="{prefix}mound" type="hfield" hfield="{prefix}mound" '
           f'pos="{x0 + half_l - TURF_MARGIN:.4f} {y:.4f} {low:.4f}" rgba="{GREEN}"/>']
  return geoms, assets


BUILDERS = {"stairs": stairs, "ramp": ramp, "blocks": blocks, "mound": mound}


def describe():
  rise = RAMP_RUN * math.tan(math.radians(RAMP_ANGLE))
  return [
    f"stairs: {STAIR_COUNT} x {STAIR_RISE * 100:.0f} cm risers, {STAIR_TREAD:.2f} m treads, "
    f"{STAIR_WIDTH:.1f} m wide, {STAIR_TOP:.1f} m flat top, the same stairs down",
    f"ramp:   {RAMP_ANGLE:.0f} deg over {RAMP_RUN:.2f} m of floor ({rise:.2f} m up), "
    f"{RAMP_WIDTH:.1f} m wide, {RAMP_TOP:.1f} m flat top, the same ramp down",
    f"blocks: {BLOCK_ROWS} x {BLOCK_COLS} wedges ({BLOCK * 100:.0f} x {BLOCK * 100:.0f} x "
    f"{BLOCK_HEIGHT * 100:.0f} cm cubes cut on the diagonal, "
    f"{math.degrees(math.atan2(BLOCK_HEIGHT, BLOCK)):.0f} deg), uphill direction per cell "
    "(robot walking in from the bottom, ^ = uphill ahead, < = to its left):",
    *[f"          {line}" for line in block_layout()],
    f"mound:  turf ({TURF * 100:.0f} cm) over a {MOUND_HEIGHT * 100:.0f} cm mound, "
    f"{MOUND_TOP_WIDTH:.1f} x {MOUND_TOP_LENGTH:.1f} m top, {MOUND_SIDE:.1f} m side and "
    f"{MOUND_END:.1f} m end slopes, +-{BUMP * 100:.0f} cm bumps",
  ]


def document(model, comment, assets, geoms, include=None):
  lines = [f'<mujoco model="{model}">', "  <!-- " + "\n       ".join(comment) + " -->"]
  if include:
    lines.append(f'  <include file="{include}"/>')
  if assets:
    lines += ["  <asset>", *assets, "  </asset>"]
  lines += ["  <worldbody>", *geoms, "  </worldbody>", "</mujoco>", ""]
  return "\n".join(lines)


def main():
  cfg = tyro.cli(Config, prog=sys.argv[0])
  assets, geoms = [], []
  for name, y in LANES.items():
    g, a = BUILDERS[name](START_X, y, "real_")
    geoms += g
    assets += a
  comment = ["Generated by scripts/make_real_terrain.py: edit the sizes there and re-run, not this file.",
             "The real test terrain (robot_logs/terrain_bags/), included by scene_go2_terrain_targets.xml.",
             "Lanes start at x = 1.5, robot facing +x: " +
             ", ".join(f"{n} y = {y:+.1f}" for n, y in LANES.items()) + ".", *describe()]
  Path(cfg.output).write_text(document("real_terrain", comment, assets, geoms))
  print(f"wrote {cfg.output}")
  if cfg.test_dir:
    for name in BUILDERS:
      g, a = BUILDERS[name](REAL_START[name], 0.0, "")
      out = Path(cfg.test_dir) / f"t_real_{name}.xml"
      out.write_text(document(f"t_real_{name}", [f"Test scene: the real {name}, starting "
                                                  f"{REAL_START[name]:.2f} m ahead of the spawn, as in the "
                                                  "recorded run. Generated by scripts/make_real_terrain.py."],
                              a, g, include="scene_go2.xml"))
      print(f"wrote {out}")
  print("\n".join(describe()))


if __name__ == "__main__":
  main()
