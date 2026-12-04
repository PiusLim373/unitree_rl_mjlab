"""Export a Go2 + Z1 WBC checkpoint for go2_z1_ctrl (deploy/robots/go2_z1).

Writes, under --out:
  exported/policy.onnx   the actor (checked against the torch policy on real observations)
  params/deploy.yaml     joints, gains and observations as in training, plus the wbc block:
                         the arm's and legs' kinematics from the training model, the floor
                         estimate, the target's speed limits and the SpaceMouse mapping
  params/tcp_bank.bin    the reachable targets (heading frame), float32 x y z qw qx qy qz,
                         without the box over the body (as training)

cmd_vel gets stage 2's heading hold (go2_z1_ctrl's heading_hold_velocity_commands);
--no-heading-hold passes the plain turn rate. The hold also suits stage 2 models trained
without it (v3), which saw heading commands half the time.

  python scripts/export_wbc_deploy.py --ckpt <run>/model_16000.pt \
    --out deploy/robots/go2_z1/config/policy/wbc/v1-2
"""

import re
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
import tyro
import yaml

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Unitree-Go2-Z1-WBC-Gentle"
HOLD_TASK = "Unitree-Go2-Z1-WBC-Rough"  # stage 2, where the heading hold is
LEGS_SDK = ("FR", "FL", "RR", "RL")
SDK_JOINTS = [f"{leg}_{j}_joint" for leg in LEGS_SDK for j in ("hip", "thigh", "calf")] + [
  f"z1_joint{i}" for i in range(1, 7)
]


def per_joint(names: list[str], values) -> list[float]:
  """A {regex: value} dict (or one value, or actuator cfgs) per joint, in `names` order."""
  if isinstance(values, (int, float)):
    return [float(values)] * len(names)
  out = []
  for n in names:
    hits = [v for k, v in values.items() if re.fullmatch(k, n)]
    assert len(hits) == 1, (n, hits)
    out.append(float(hits[0]))
  return out


def chain(model: mujoco.MjModel, site: str, policy_joints: list[str]) -> list[dict]:
  """base_link -> site: each body's offset (pos, quat w x y z) then its hinge (policy index, axis)."""
  sid = model.site(site).id
  bodies, b = [], model.site_bodyid[sid]
  while model.body(b).name != "base_link":
    bodies.append(b)
    b = model.body_parentid[b]
  links = []
  for b in reversed(bodies):
    link = {"pos": model.body_pos[b].round(6).tolist(), "quat": model.body_quat[b].round(8).tolist()}
    jnts = [j for j in range(model.njnt) if model.jnt_bodyid[j] == b]
    if jnts:
      (j,) = jnts
      assert model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not model.jnt_pos[j].any()
      link |= {"joint": policy_joints.index(model.joint(j).name), "axis": model.jnt_axis[j].round(6).tolist()}
    links.append(link)
  links.append({"pos": model.site_pos[sid].round(6).tolist(), "quat": model.site_quat[sid].round(8).tolist()})
  return links


def main(ckpt: str, out: str, eval_steps: int = 200, heading_hold: bool = True) -> None:
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from src.assets.robots.unitree_go2_z1.go2_z1_constants import get_spec

  out_dir = Path(out)
  (out_dir / "exported").mkdir(parents=True, exist_ok=True)
  (out_dir / "params").mkdir(parents=True, exist_ok=True)

  cfg = load_env_cfg(TASK, play=False)
  cfg.scene.num_envs = 16
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  agent = load_rl_cfg(TASK)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=agent.clip_actions)
  runner = load_runner_cls(TASK)(env, asdict(agent), device=device)
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
  runner.export_deploy_onnx(str(out_dir / "exported") + "/")
  policy = runner.get_inference_policy(device=device)

  # ONNX vs torch on the observations of a short run.
  sess = ort.InferenceSession(str(out_dir / "exported" / "policy.onnx"))
  worst = 0.0
  with torch.no_grad():
    obs = env.get_observations()
    for _ in range(eval_steps):
      action = policy(obs)
      for row, act in zip(obs["actor"].cpu().numpy(), action.cpu().numpy()):  # the ONNX takes one robot
        onnx = sess.run(None, {sess.get_inputs()[0].name: row[None]})[0][0]
        worst = max(worst, float(np.abs(onnx - act).max()))
      obs, _, _, _ = env.step(action)
  print(f"ONNX vs torch, {eval_steps} steps x {cfg.scene.num_envs} robots: max action difference {worst:.2e}")
  assert worst < 1e-4

  base = env.unwrapped
  robot = base.scene["robot"]
  joints = list(robot.joint_names)
  action_term = base.action_manager.get_term("joint_pos")
  assert list(action_term.target_names) == joints, "action order != joint order"
  default = robot.data.default_joint_pos[0].cpu().tolist()
  acts = cfg.scene.entities["robot"].articulation.actuators
  gains = {name: {} for name in ("stiffness", "damping")}
  for act in acts:
    for expr in act.target_names_expr:
      gains["stiffness"][expr] = act.stiffness
      gains["damping"][expr] = act.damping
  kp, kd = per_joint(joints, gains["stiffness"]), per_joint(joints, gains["damping"])
  sdk_of = [SDK_JOINTS.index(n) for n in joints]
  kp_sdk, kd_sdk = [0.0] * len(joints), [0.0] * len(joints)
  for i, s in enumerate(sdk_of):
    kp_sdk[s], kd_sdk[s] = kp[i], kd[i]
  scale = per_joint(joints, cfg.actions["joint_pos"].scale)

  tcp_cfg = cfg.commands["tcp"]
  twist = cfg.commands["twist"].ranges
  scan = cfg.observations["actor"].terms["height_scan"]
  model = get_spec().compile()
  n_j = len(joints)

  cmd_term, cmd_params = "velocity_commands", {"command_name": "base_velocity"}
  if heading_hold:
    hold = load_env_cfg(HOLD_TASK, play=False).commands["twist"]
    cmd_term = "heading_hold_velocity_commands"
    cmd_params |= {"hold_stiffness": hold.hold_stiffness, "max_ang_vel": hold.max_ang_vel, "hold_threshold": hold.hold_threshold}

  def term(n_values: int, history: int, params=None, clip=None, scale_value: float = 1.0) -> dict:
    return {"params": params or {}, "clip": clip, "scale": [scale_value] * n_values, "history_length": history}

  deploy = {
    "joint_ids_map": sdk_of,
    "step_dt": cfg.sim.mujoco.timestep * cfg.decimation,
    "stiffness": kp_sdk,
    "damping": kd_sdk,
    "default_joint_pos": [round(v, 6) for v in default],
    "commands": {
      "base_velocity": {
        "deadzone": 0.05,
        "dpad_lin_vel_x": 0.5,
        "dpad_lin_vel_y": 0.3,
        "ranges": {
          "lin_vel_x": list(twist.lin_vel_x),
          "lin_vel_y": list(twist.lin_vel_y),
          "ang_vel_z": list(twist.ang_vel_z),
          "heading": None,
        },
      }
    },
    "actions": {
      "JointPositionAction": {
        "clip": None, "joint_names": [".*"], "scale": scale, "offset": [round(v, 6) for v in default], "joint_ids": None,
      }
    },
    "observations": {
      "base_ang_vel": term(3, 5),
      "projected_gravity": term(3, 5),
      cmd_term: term(3, 5, cmd_params),
      "gait_phase": term(2, 5, {"period": cfg.observations["actor"].terms["phase"].params["period"]}),
      "joint_pos_rel": term(n_j, 5),
      "joint_vel_rel": term(n_j, 5),
      "last_action": term(n_j, 5),
      "height_scan": term(
        187, 1, {"topic": "rt/height_scan", "width": 17, "height": 11, "max_age": 0.1, "flat_height": 0.30},
        clip=list(scan.clip), scale_value=scan.scale,
      ),
      "tcp_target": term(9, 1),
      "tcp_pose": term(9, 1),
      "tcp_error": term(6, 1),
    },
    "wbc": {
      "kinematics": {
        "tcp": chain(model, tcp_cfg.site_name, joints),
        "feet": [chain(model, f, joints) for f in LEGS_SDK],  # LowState foot_force order
      },
      "foot_radius": tcp_cfg.foot_radius,
      "floor_smoothing": tcp_cfg.floor_smoothing,
      "contact_force": 5.0,
      "max_speed": tcp_cfg.max_speed,
      "max_turn": tcp_cfg.max_turn,
      "keep_out": list(tcp_cfg.keep_out),
      "marker_topic": "rt/wbc_target",
    },
  }

  # Bank: as training (box over the body removed).
  bank = np.load(tcp_cfg.bank_path)
  pos, quat = bank["tcp_pos"].astype(np.float32), bank["tcp_quat"].astype(np.float32)
  hx, hy, top = tcp_cfg.keep_out
  keep = ~((np.abs(pos[:, 0]) < hx) & (np.abs(pos[:, 1]) < hy) & (pos[:, 2] < top))
  pos, quat = pos[keep], quat[keep]
  np.concatenate([pos, quat], axis=1).astype("<f4").tofile(out_dir / "params" / "tcp_bank.bin")
  # The controller reads paths from its robot folder (<robot>/config/policy/...), as policy_dir.
  robot_dir = next(p.parent for p in out_dir.resolve().parents if p.name == "config")
  # Reach check: held targets near bank poses (v1-2 model_16000, training env) are tracked ~93%+
  # of the time within this distance, ~80% just past it.
  deploy["wbc"]["bank"] = {
    "file": str(out_dir.resolve().relative_to(robot_dir) / "params" / "tcp_bank.bin"),
    "count": int(len(pos)),
    "rad_to_m": 0.5,
    "max_dist": 0.19,
    "home_pos": bank["home_pos"].round(6).tolist(),
    "home_quat": bank["home_quat"].round(8).tolist(),
  }

  header = (
    f"# Unitree-Go2-Z1-WBC ({Path(ckpt).parent.name}/{Path(ckpt).name}), written by scripts/export_wbc_deploy.py.\n"
    "# Policy input: 65 values per step x 5-step history = 325, each term's history oldest -> newest, then the\n"
    "# 187-value height scan and the TCP terms (target, pose, error in the body frame), current only = 536.\n"
    "# Policy joint order: FL, FR, RL, RR (hip, thigh, calf), then z1_joint1-6; joint_ids_map maps it to the\n"
    "# SDK slots (legs FR, FL, RR, RL, then the arm in 12-17). stiffness and damping are in SDK order.\n"
  )
  path = out_dir / "params" / "deploy.yaml"
  path.write_text(header + yaml.safe_dump(deploy, sort_keys=False, default_flow_style=None, width=120))
  print(f"wrote {path}, {len(pos)} bank targets, reach check {deploy['wbc']['bank']['max_dist']} m")
  env.close()


if __name__ == "__main__":
  tyro.cli(main)
