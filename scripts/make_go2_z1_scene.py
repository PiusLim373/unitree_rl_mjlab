"""Write the Go2 + Z1 Sim2Sim scenes (simulate/, go2_z1_ctrl) from the Go2 ones.

The Z1 (src/assets/robots/unitree_go2_z1/xmls/z1.xml) is attached to base_link as in
training (go2_z1_constants.get_spec: same mount, prefix z1_), with the training's arm
armature and torque limits. The bridge drives actuator i from sensors i, i + nu and
i + 2 nu, so the sensors are rebuilt: position, velocity and torque of the 12 legs, the
6 arm joints (LowCmd / LowState slots 12-17) and the gripper jaw (slot 18), then the scene's
other sensors, then a touch sensor per foot (LowState foot_force).

The jaw hinges here only (training's z1.xml keeps it fixed closed): unitree_ros jointGripper,
about y, -90 deg open to 0 closed, the jaws as separate collision boxes. scene_go2_z1.xml
also gets things to grab: small items on a table, a tote and a cart with handles, a drawer.

  python scripts/make_go2_z1_scene.py
"""

import math
import random
from pathlib import Path

import mujoco

from src.assets.robots.unitree_go2_z1.go2_z1_constants import (
  Z1_ACTUATOR_BASE,
  Z1_ACTUATOR_SHOULDER,
  Z1_MOUNT_POS,
  Z1_PREFIX,
  Z1_XML,
)

GO2_XMLS = Path("src/assets/robots/unitree_go2/xmls")
OUT_DIR = Z1_XML.parent
SCENES = {  # source -> (output, with the props)
  "scene_go2.xml": ("scene_go2_z1.xml", True),
  "scene_go2_perceptive.xml": ("scene_go2_z1_terrain.xml", False),
}
ARM_JOINTS = [f"{Z1_PREFIX}joint{i}" for i in range(1, 7)]
ARM_EFFORT = {f"{Z1_PREFIX}joint2": Z1_ACTUATOR_SHOULDER.effort_limit}
GRIPPER = f"{Z1_PREFIX}jointGripper"
GRIPPER_EFFORT = 5.0  # Nm: caps the squeeze (go2_z1_ctrl's kp sets it below this)
GRIP = dict(friction=[1.5, 0.02, 0.002], condim=4, priority=2)  # jaws and props: no slipping turn
FEET = ("FR", "FL", "RR", "RL")


def absolute_meshes(spec: mujoco.MjSpec, folder: Path) -> None:
  spec.meshdir = ""
  for mesh in spec.meshes:
    mesh.file = str((folder / "assets" / Path(mesh.file).name).resolve())


def add_gripper(spec: mujoco.MjSpec) -> None:
  """The jaw on a hinge and a motor (after the arm's: slot 18). Mesh extents, stator frame: the
  fixed jaw is x 0.073-0.149 under z -0.009; the moving jaw (hinge at x 0.049) closes onto it."""
  body = spec.geom(f"{Z1_PREFIX}gripper_collision")
  body.size, body.pos = [0.040, 0.041, 0.0345], [0.033, 0.0, -0.002]  # the stator without the jaw
  spec.body(f"{Z1_PREFIX}gripper_stator").add_geom(
    name=f"{Z1_PREFIX}jaw_fixed_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.038, 0.035, 0.0125],
    pos=[0.111, 0.0, -0.0225], group=3, density=0, **GRIP,
  )
  mover = spec.body(f"{Z1_PREFIX}gripper_mover")
  mover.add_joint(name=GRIPPER, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[-math.pi / 2, 0.0],
                  armature=0.01, damping=0.2, frictionloss=0.1)
  mover.add_geom(
    name=f"{Z1_PREFIX}jaw_moving_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.040, 0.035, 0.0115],
    pos=[0.060, 0.0, 0.0035], group=3, density=0, **GRIP,
  )
  spec.add_actuator(name=GRIPPER, target=GRIPPER, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrllimited=1,
                    ctrlrange=[-GRIPPER_EFFORT, GRIPPER_EFFORT])


def box(body, name, size, pos, rgba, **kw):
  return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=rgba, **kw)


def bar(body, name, start, end, radius, rgba, **kw):
  return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*start, *end], size=[radius, 0, 0],
                       rgba=rgba, **kw)


def add_props(spec: mujoco.MjSpec) -> None:
  """Things to grab around the start pose (facing +x), all well under training's 1 kg payload:
  ahead a table (top 0.35 m) with a cube, a can and a ball; small items on the floor in front;
  left a tote with a carry handle; front left a light box with a handle to drag across a patch of
  uneven ground; right a cart that slides on the floor with a handle bar to pull; behind a
  cabinet with a drawer to pull open."""
  world = spec.worldbody
  wood, metal, grip = [0.6, 0.45, 0.3, 1], [0.6, 0.6, 0.65, 1], [0.15, 0.15, 0.15, 1]

  table = world.add_body(name="table", pos=[1.1, 0.0, 0.0])
  box(table, "table_top", [0.25, 0.35, 0.015], [0, 0, 0.335], wood)
  for i, (x, y) in enumerate([(0.22, 0.32), (0.22, -0.32), (-0.22, 0.32), (-0.22, -0.32)]):
    box(table, f"table_leg{i}", [0.015, 0.015, 0.16], [x, y, 0.16], wood)
  top = 0.35
  items = [  # name, geom, size, mass, colour, y
    ("cube", mujoco.mjtGeom.mjGEOM_BOX, [0.02, 0.02, 0.02], 0.1, [0.85, 0.2, 0.2, 1], 0.18),
    ("can", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.03, 0.05, 0], 0.2, [0.2, 0.4, 0.85, 1], 0.0),
    ("ball", mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], 0.05, [0.95, 0.8, 0.1, 1], -0.18),
  ]
  for name, kind, size, mass, rgba, y in items:
    half = size[0] if kind == mujoco.mjtGeom.mjGEOM_SPHERE else size[2] if kind == mujoco.mjtGeom.mjGEOM_BOX else size[1]
    body = world.add_body(name=name, pos=[1.0, y, top + half + 0.002])
    body.add_freejoint()
    body.add_geom(name=name, type=kind, size=size, mass=mass, rgba=rgba, **GRIP)
  block = world.add_body(name="block", pos=[0.8, 0.45, 0.032])
  block.add_freejoint()
  box(block, "block", [0.03, 0.03, 0.03], [0, 0, 0], [0.3, 0.75, 0.3, 1], mass=0.15, **GRIP)
  floor_items = [  # name, geom, size, mass, colour, pos (on the floor), yaw (deg)
    ("floor_can", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.03, 0.04, 0], 0.1, [0.95, 0.5, 0.1, 1], [0.75, -0.45], 0),
    ("floor_ball", mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], 0.05, [0.6, 0.3, 0.8, 1], [0.6, -0.7], 0),
    ("floor_brick", mujoco.mjtGeom.mjGEOM_BOX, [0.03, 0.02, 0.025], 0.1, [0.2, 0.75, 0.8, 1], [0.6, 0.7], 30),
    ("floor_stick", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.015, 0.075, 0], 0.05, [0.9, 0.9, 0.9, 1], [0.7, 0.25], 45),
  ]
  for name, kind, size, mass, rgba, (x, y), yaw in floor_items:
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:  # lying down: its axis along x, then the yaw
      half, quat = size[0], [math.cos(math.radians(yaw) / 2), 0, 0, math.sin(math.radians(yaw) / 2)]
      body = world.add_body(name=name, pos=[x, y, half + 0.002], quat=quat)
      body.add_freejoint()
      body.add_geom(name=name, type=kind, size=size, quat=[0.7071, 0, 0.7071, 0], mass=mass, rgba=rgba, **GRIP)
      continue
    half = size[0] if kind == mujoco.mjtGeom.mjGEOM_SPHERE else size[2] if kind == mujoco.mjtGeom.mjGEOM_BOX else size[1]
    quat = [math.cos(math.radians(yaw) / 2), 0, 0, math.sin(math.radians(yaw) / 2)]
    body = world.add_body(name=name, pos=[x, y, half + 0.002], quat=quat)
    body.add_freejoint()
    body.add_geom(name=name, type=kind, size=size, mass=mass, rgba=rgba, **GRIP)

  # Uneven ground front left: 0.2 m cells 0.5-1.8 cm high (fixed seed), and a light box with a
  # handle on top waiting on the flat floor before it, to drag across.
  rng = random.Random(0)
  for i in range(7):
    for j in range(7):
      h = rng.uniform(0.005, 0.018)
      shade = 0.45 + 0.25 * rng.random()
      world.add_geom(name=f"bump_{i}_{j}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, h / 2],
                     pos=[1.9 + 0.2 * i, 0.7 + 0.2 * j, h / 2], rgba=[shade, shade * 0.95, shade * 0.85, 1])
  drag = world.add_body(name="drag_box", pos=[1.5, 1.3, 0.002])
  drag.add_freejoint()
  tan = [0.75, 0.6, 0.4, 1]
  # On two rounded runners (a sled) so its ends ride over the cell edges instead of catching.
  box(drag, "drag_box", [0.15, 0.10, 0.06], [0, 0, 0.09], tan, mass=0.35)
  for i, y in enumerate((0.07, -0.07)):
    bar(drag, f"drag_runner{i}", [0.125, y, 0.025], [-0.125, y, 0.025], 0.025, grip, mass=0.025,
        friction=[0.5, 0.005, 0.0001], priority=2)
  for i, x in enumerate((0.1, -0.1)):
    bar(drag, f"drag_post{i}", [x, 0, 0.15], [x, 0, 0.28], 0.008, grip, mass=0.02)
  bar(drag, "drag_handle", [0.1, 0, 0.28], [-0.1, 0, 0.28], 0.012, grip, mass=0.03, **GRIP)

  # Tote, open top, with a handle bar over it along its length (0.3 m up).
  tote = world.add_body(name="tote", pos=[0.8, 1.0, 0.002])
  tote.add_freejoint()
  blue = [0.25, 0.45, 0.7, 1]
  box(tote, "tote_floor", [0.15, 0.10, 0.005], [0, 0, 0.005], blue, mass=0.1, **GRIP)
  for i, (size, pos) in enumerate([([0.15, 0.005, 0.06], [0, 0.095, 0.06]), ([0.15, 0.005, 0.06], [0, -0.095, 0.06]),
                                   ([0.005, 0.10, 0.06], [0.145, 0, 0.06]), ([0.005, 0.10, 0.06], [-0.145, 0, 0.06])]):
    box(tote, f"tote_wall{i}", size, pos, blue, mass=0.05, **GRIP)
  for i, x in enumerate((0.13, -0.13)):
    bar(tote, f"tote_post{i}", [x, 0, 0.12], [x, 0, 0.29], 0.008, grip, mass=0.02)
  bar(tote, "tote_handle", [0.13, 0, 0.29], [-0.13, 0, 0.29], 0.012, grip, mass=0.04, **GRIP)

  # Cart on the floor (planar slide, rolling drag), handle bar across its back 0.45 m up.
  cart = world.add_body(name="cart", pos=[0.8, -1.0, 0.0])
  for name, kind, axis in (("cart_x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]),
                           ("cart_y", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
                           ("cart_yaw", mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1])):
    cart.add_joint(name=name, type=kind, axis=axis, damping=8.0 if kind == mujoco.mjtJoint.mjJNT_SLIDE else 1.0)
  box(cart, "cart_deck", [0.25, 0.18, 0.02], [0, 0, 0.08], metal, mass=2.0)
  for i, (x, y) in enumerate([(0.2, 0.15), (0.2, -0.15), (-0.2, 0.15), (-0.2, -0.15)]):
    cart.add_geom(name=f"cart_wheel{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.01, 0],
                  pos=[x, y, 0.03], quat=[0.7071, 0.7071, 0, 0], rgba=grip, contype=0, conaffinity=0, mass=0.05)
  for i, y in enumerate((0.15, -0.15)):
    bar(cart, f"cart_post{i}", [-0.24, y, 0.1], [-0.24, y, 0.45], 0.012, metal, mass=0.1)
  bar(cart, "cart_handle", [-0.24, 0.17, 0.45], [-0.24, -0.17, 0.45], 0.014, grip, mass=0.05, **GRIP)

  # Cabinet behind the start (front facing +x) with a drawer that pulls out 0.3 m.
  cab = world.add_body(name="cabinet", pos=[-1.25, 0.0, 0.0])
  box(cab, "cabinet_body", [0.2, 0.28, 0.25], [0, 0, 0.25], wood)
  drawer = cab.add_body(name="drawer", pos=[0.2, 0.0, 0.32])
  drawer.add_joint(name="drawer", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0.0, 0.3], damping=5.0)
  box(drawer, "drawer_front", [0.01, 0.25, 0.08], [0.012, 0, 0], [0.7, 0.55, 0.38, 1], mass=0.5)
  box(drawer, "drawer_box", [0.18, 0.23, 0.07], [-0.17, 0, 0], [0.5, 0.38, 0.25, 1], mass=0.5,
      contype=0, conaffinity=0)
  for i, y in enumerate((0.08, -0.08)):
    bar(drawer, f"drawer_post{i}", [0.02, y, 0.0], [0.06, y, 0.0], 0.008, grip, mass=0.01)
  bar(drawer, "drawer_handle", [0.06, 0.09, 0.0], [0.06, -0.09, 0.0], 0.011, grip, mass=0.02, **GRIP)


def build(src: Path, props: bool) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(src))
  z1 = mujoco.MjSpec.from_file(str(Z1_XML))
  # Absolute while compiling; main() writes them relative to the output folder.
  absolute_meshes(spec, GO2_XMLS)
  absolute_meshes(z1, Z1_XML.parent)
  spec.attach(z1, prefix=Z1_PREFIX, frame=spec.body("base_link").add_frame(pos=Z1_MOUNT_POS))
  for key in list(spec.keys):  # rebuilt below for the new joints
    spec.delete(key)

  for name in ARM_JOINTS:
    spec.joint(name).armature = Z1_ACTUATOR_BASE.armature
    limit = ARM_EFFORT.get(name, Z1_ACTUATOR_BASE.effort_limit)
    spec.add_actuator(
      name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrllimited=1, ctrlrange=[-limit, limit]
    )
  add_gripper(spec)
  if props:
    add_props(spec)
  motors = [a.target for a in spec.actuators]

  # Touch sites around the foot spheres (a little larger, so resting contacts count).
  for foot in FEET:
    geom = spec.geom(foot)
    geom.parent.add_site(name=f"{foot}_touch", pos=geom.pos, size=[geom.size[0] * 1.5, 0, 0], group=5)

  others = [
    dict(name=s.name, type=s.type, objtype=s.objtype, objname=s.objname, noise=s.noise)
    for s in spec.sensors
    if s.type not in (mujoco.mjtSensor.mjSENS_JOINTPOS, mujoco.mjtSensor.mjSENS_JOINTVEL,
                      mujoco.mjtSensor.mjSENS_JOINTACTFRC)
  ]
  for s in list(spec.sensors):
    spec.delete(s)
  for kind, suffix, noise in (
    (mujoco.mjtSensor.mjSENS_JOINTPOS, "pos", 0.0),
    (mujoco.mjtSensor.mjSENS_JOINTVEL, "vel", 0.0),
    (mujoco.mjtSensor.mjSENS_JOINTACTFRC, "torque", 0.01),
  ):
    for joint in motors:
      spec.add_sensor(name=f"{joint.removesuffix('_joint')}_{suffix}", type=kind,
                      objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=joint, noise=noise)
  for s in others:
    spec.add_sensor(**s)
  for foot in FEET:
    spec.add_sensor(name=f"{foot}_foot_force", type=mujoco.mjtSensor.mjSENS_TOUCH,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{foot}_touch")
  add_start_key(spec)
  return spec


def add_start_key(spec: mujoco.MjSpec) -> None:
  """Keyframe "start" (the simulator's reset): lying with the legs folded (go2_z1_ctrl JointLock's
  first keyframe) and the arm folded, just above the floor. From qpos0 (legs straight, 0.445 m up)
  the arm's weight behind the shoulder can sit the robot back on landing."""
  model = spec.compile()
  data = mujoco.MjData(model)
  data.qpos[:] = model.qpos0
  for leg in FEET:
    data.qpos[model.joint(f"{leg}_thigh_joint").qposadr[0]] = 1.36
    data.qpos[model.joint(f"{leg}_calf_joint").qposadr[0]] = -2.65
  mujoco.mj_kinematics(model, data)
  robot = model.body("base_link").id
  collide = [g for g in range(model.ngeom)
             if model.geom_contype[g] and model.body_rootid[model.geom_bodyid[g]] == robot]
  lowest = min(data.geom_xpos[g, 2] - model.geom_rbound[g] for g in collide)
  data.qpos[2] += 0.01 - lowest
  spec.add_key(name="start", qpos=data.qpos.tolist())


def main():
  for src, (out, props) in SCENES.items():
    spec = build(GO2_XMLS / src, props)
    path = OUT_DIR / out
    spec.modelname = Path(out).stem
    xml = spec.to_xml()
    xml = xml.replace(str((GO2_XMLS / "assets").resolve()), "../../unitree_go2/xmls/assets")
    xml = xml.replace(str((Z1_XML.parent / "assets").resolve()), "assets")
    head, rest = xml.split("\n", 1)
    path.write_text(f"{head}\n  <!-- Generated by scripts/make_go2_z1_scene.py from {src}: edit that, not this. -->\n{rest}")
    model = mujoco.MjModel.from_xml_path(str(path))
    print(f"{path}: nu {model.nu}, nq {model.nq}, sensors {model.nsensor}, mass {model.body_subtreemass[1]:.2f} kg")


if __name__ == "__main__":
  main()
