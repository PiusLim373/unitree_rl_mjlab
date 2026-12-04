"""Evaluate a Go2 + Z1 WBC policy: TCP tracking standing and walking (and stairs).

Phases, each from a fresh reset with the whole target bank (no curriculum, no pushes,
the actor's training noise, the policy's mean action):
  stand   cmd_vel 0: TCP errors while holding targets (PAKE's thresholds: 5 cm, 0.2 rad),
          also per target region (front, back, side, low, high).
  walk    cmd_vel always non-zero (the task's ranges): TCP errors while holding targets,
          xy speed error.
  stairs  (--stairs, rough task) 0.5 m/s ahead for 20 s on the stair tiles of the three
          hardest levels, holding carry poses: share that get 3.6 m out without falling,
          and share that turn more than 45 deg away from straight ahead.
Stand and walk run on the easiest terrain level (near flat).
Also: falls per robot per minute, and the share of steps with the arm on the robot or the
ground, or a thigh/calf or the base/hips on the ground, and the body height above the
planted feet (TCP target not low). Standing, a base/hip touch lighter
than the robot's weight isn't a fall (resting on a bump while crouching for a low target).

  python scripts/eval_wbc.py --ckpt logs/rsl_rl/go2_z1_wbc/<run>/model_N.pt --json out.json
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from ckpt_compat import match_actor_history

POS_OK, ORI_OK = 0.05, 0.2
LOW_TARGET = 0.30  # m above the floor: below it the body may crouch (the walking_height reward's)
TURNED = 0.785  # rad
STAND_FALL_FORCE = 200.0  # N, about the Go2 + Z1's weight
REGIONS = {
  "front": lambda p: p[:, 0] > 0.25,
  "back": lambda p: p[:, 0] < -0.15,
  "side": lambda p: p[:, 1].abs() > 0.3,
  "low": lambda p: p[:, 2] < 0.3,
  "high": lambda p: p[:, 2] > 0.8,
}


def touching(sensor, threshold: float) -> torch.Tensor:
  return (torch.norm(sensor.data.force_history, dim=-1) > threshold).flatten(1).any(dim=1)


def run_phase(
  env, policy, seconds: float, tag: str, out: dict, regions: bool = False, cross: bool = False,
  fall_force: float | None = None,
):
  base = env.unwrapped
  robot = base.scene["robot"]
  tcp = base.command_manager.get_term("tcp")
  arm_touch, arm_ground = base.scene["arm_touch"], base.scene["arm_ground"]
  leg, body = base.scene["leg_ground_touch"], base.scene["body_ground_touch"]
  n = base.num_envs
  # A base/hip touch above fall_force ends the episode (a fall); training's threshold otherwise.
  contact = base.termination_manager.get_term_cfg("body_contact")
  touch_force = contact.params["force_threshold"]
  if fall_force is not None:
    contact.params["force_threshold"] = fall_force
  base.reset()
  origin = robot.data.root_link_pos_w[:, :2].clone()
  pos_all, ori_all, goal_all = [], [], []
  falls = torch.zeros(n, device=base.device)
  fell_before = torch.zeros(n, dtype=torch.bool, device=base.device)
  crossed = torch.zeros(n, dtype=torch.bool, device=base.device)
  turned = torch.zeros(n, dtype=torch.bool, device=base.device)
  yaw0 = robot.data.heading_w.clone()
  steps = vel_err = arm_t = arm_g = leg_t = body_t = height = height_n = 0.0
  with torch.no_grad():
    obs = env.get_observations()
    for _ in range(int(seconds / base.step_dt)):
      obs, _, _, _ = env.step(policy(obs))
      fell = base.reset_terminated
      falls += fell
      fell_before |= fell
      alive = ~fell
      hold = tcp.holding & alive
      pos, ori = tcp.errors()
      pos_all.append(pos[hold])
      ori_all.append(ori[hold])
      goal_all.append(tcp.goal_pos[hold])
      cmd = base.command_manager.get_command("twist")
      vel_err += torch.norm(cmd[:, :2] - robot.data.root_link_lin_vel_b[:, :2], dim=-1)[alive].sum().item()
      arm_t += touching(arm_touch, 1.0)[alive].sum().item()
      arm_g += touching(arm_ground, 5.0)[alive].sum().item()
      leg_t += touching(leg, 10.0)[alive].sum().item()
      body_t += touching(body, touch_force)[alive].sum().item()
      steps += alive.sum().item()
      tall = alive & (tcp.cmd_pos[:, 2] >= LOW_TARGET)
      height += (robot.data.root_link_pos_w[:, 2] - tcp.floor_z)[tall].sum().item()
      height_n += tall.sum().item()
      if cross:
        yaw = torch.remainder(robot.data.heading_w - yaw0 + torch.pi, 2 * torch.pi) - torch.pi
        turned |= (yaw.abs() > TURNED) & ~fell_before  # until the first fall (a reset turns it)
        d = (robot.data.root_link_pos_w[:, :2] - origin).abs().amax(dim=-1)
        crossed |= (d >= 3.6) & ~fell_before & alive
  contact.params["force_threshold"] = touch_force
  pos, ori, goal = torch.cat(pos_all), torch.cat(ori_all), torch.cat(goal_all)
  ok = (pos < POS_OK) & (ori < ORI_OK)
  out[f"{tag}_pos_err"] = pos.mean().item()
  out[f"{tag}_pos_err_p90"] = pos.quantile(0.9).item() if len(pos) < 2**24 else pos[::4].quantile(0.9).item()
  out[f"{tag}_ori_err"] = ori.mean().item()
  out[f"{tag}_within"] = ok.float().mean().item() * 100
  out[f"{tag}_vel_err"] = vel_err / max(steps, 1)
  out[f"{tag}_falls_per_min"] = falls.mean().item() / (seconds / 60)
  out[f"{tag}_arm_touch"] = arm_t / max(steps, 1) * 100
  out[f"{tag}_arm_ground"] = arm_g / max(steps, 1) * 100
  out[f"{tag}_leg_touch"] = leg_t / max(steps, 1) * 100
  out[f"{tag}_body_touch"] = body_t / max(steps, 1) * 100
  out[f"{tag}_height"] = height / max(height_n, 1)
  if regions:
    for name, sel in REGIONS.items():
      m = sel(goal)
      out[f"{tag}_{name}_within"] = ok[m].float().mean().item() * 100 if m.any() else float("nan")
      out[f"{tag}_{name}_pos_err"] = pos[m].mean().item() if m.any() else float("nan")
  if cross:
    out[f"{tag}_crossed"] = crossed.float().mean().item() * 100
    out[f"{tag}_turned"] = turned.float().mean().item() * 100


def main(
  ckpt: str,
  task: str = "Unitree-Go2-Z1-WBC-Gentle",
  num_envs: int = 512,
  seconds: float = 60.0,
  stairs: bool = False,
  seed: int = 0,
  json_path: str | None = None,
) -> None:
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401

  cfg = load_env_cfg(task, play=False)
  match_actor_history(cfg, ckpt)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  cfg.curriculum = {}
  cfg.events.pop("push_robot", None)
  cfg.episode_length_s = 1e6  # every termination is a fall
  cfg.commands["tcp"].reach = 1.0
  gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
  if gen is not None:
    gen.seed = seed

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  agent = load_rl_cfg(task)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=agent.clip_actions)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device=device)
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)
  base = env.unwrapped
  twist = base.command_manager.get_term("twist")
  tcp = base.command_manager.get_term("tcp")
  terrain = base.scene.terrain

  def place(levels: torch.Tensor, types: torch.Tensor) -> None:
    terrain.terrain_levels[:] = levels
    terrain.terrain_types[:] = types
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]

  ids = torch.arange(num_envs, device=base.device)
  if gen is not None:
    place(torch.zeros_like(ids), ids % gen.num_cols)

  out: dict = {}
  twist.cfg.rel_standing_envs = 1.0
  run_phase(env, policy, seconds, "stand", out, regions=True, fall_force=STAND_FALL_FORCE)
  twist.cfg.rel_standing_envs = 0.0
  run_phase(env, policy, seconds, "walk", out)

  if stairs:
    assert gen is not None, "--stairs needs the rough task"
    names = list(gen.sub_terrains.keys())
    props = torch.tensor([gen.sub_terrains[k].proportion for k in names])
    cum = torch.cumsum(props / props.sum(), 0)
    col_type = [names[int(torch.nonzero(c / gen.num_cols + 0.001 < cum)[0])] for c in range(gen.num_cols)]
    stair_cols = [c for c, t in enumerate(col_type) if t in ("pyramid_stairs", "pyramid_stairs_inv")]
    cols = torch.tensor(stair_cols, device=base.device)
    place(gen.num_rows - 1 - ids % 3, cols[(ids // 3) % len(cols)])
    twist.cfg.ranges.lin_vel_x = (0.5, 0.5)
    twist.cfg.ranges.lin_vel_y = (0.0, 0.0)
    twist.cfg.ranges.ang_vel_z = (0.0, 0.0)
    twist.cfg.heading_command = False
    twist.cfg.rel_heading_envs = 0.0
    twist.cfg.resampling_time_range = (1e6, 1e6)
    tcp.cfg.carry_share = (1.0, 1.0)
    run_phase(env, policy, 20.0, "stairs", out, cross=True)
  env.close()

  print(f"\n{ckpt}\n{task}, {num_envs} robots, {seconds:.0f} s per phase")
  for k, v in out.items():
    print(f"  {k:28s} {v:8.3f}")
  if json_path:
    Path(json_path).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
  sys.exit(tyro.cli(main))
