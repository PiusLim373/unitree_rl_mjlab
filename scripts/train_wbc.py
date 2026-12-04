"""Train the Go2 + Z1 WBC recipe in stages (as train_upright.py).

Each stage trains its task from the previous stage's checkpoint (the iteration count
carries on), copies the task's code into the run's code/ folder, evaluates its last
checkpoints newest first (scripts/eval_wbc.py) and goes on from the one that passes the
stage's check furthest inside it; it stops if none does. Stages (src/tasks/wbc):
  S1 gentle rough ground (S2's easiest terrain): reach the TCP targets, standing and walking
     (from scratch);
  S2 rough terrain and 20 cm stairs, carry poses likelier on harder terrain.

Runs are named wbc_go2z1_v<version>-<stage> (one cluster job per stage: --end-stage 1,
then --start-stage 2 --from-checkpoint). The summary is
logs/rsl_rl/go2_z1_wbc/wbc_go2z1_v<version>.json; each stage's training output goes
next to it (..._stdout.log), its evals into the run folder (eval_model_<N>.log, .json).

  python scripts/train_wbc.py --version 1 --end-stage 1
  python scripts/train_wbc.py --version 1 --start-stage 2 --from-checkpoint <model_N.pt>
"""

import json
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import tyro

EXPERIMENT = Path("logs/rsl_rl/go2_z1_wbc")
CANDIDATES = 3
CODE = (
  "src/tasks/wbc/wbc_env_cfg.py",
  "src/tasks/wbc/mdp/commands.py",
  "src/tasks/wbc/mdp/curriculums.py",
  "src/tasks/wbc/mdp/heading_hold.py",
  "src/tasks/wbc/mdp/observations.py",
  "src/tasks/wbc/mdp/rewards.py",
  "src/tasks/wbc/mdp/scan.py",
  "src/tasks/wbc/config/go2_z1/env_cfgs.py",
  "src/tasks/wbc/config/go2_z1/rl_cfg.py",
  "src/tasks/velocity/config/go2/env_cfgs.py",
  "src/tasks/velocity/mdp/instant_scan.py",
  "src/tasks/velocity/terrains.py",
  "src/assets/robots/unitree_go2_z1/go2_z1_constants.py",
  "src/assets/robots/unitree_go2_z1/xmls/z1.xml",
  "scripts/build_tcp_bank.py",
  "scripts/eval_wbc.py",
  "scripts/train_wbc.py",
)


@dataclass(frozen=True)
class Stage:
  task: str
  iterations: int
  checks: dict[str, float]  # eval result -> the least that passes
  goal: str
  limits: dict[str, float] = field(default_factory=dict)  # eval result -> the most that passes
  stairs: bool = False


# PAKE's thresholds (5 cm, 0.2 rad) as the mean while holding; walking gets more room.
_TRACK = {"stand_pos_err": 0.05, "stand_ori_err": 0.2, "walk_pos_err": 0.08, "walk_ori_err": 0.3}
_WALK = {"walk_vel_err": 0.25}
# Falls per robot per minute, and % of steps with the arm on the robot / ground or a shin down.
_SAFE = {
  "stand_falls_per_min": 0.05, "walk_falls_per_min": 0.05,
  "stand_arm_touch": 2.0, "walk_arm_touch": 2.0, "stand_arm_ground": 2.0, "walk_arm_ground": 2.0,
  "stand_leg_touch": 5.0, "walk_leg_touch": 5.0,
}
STAGES = {
  1: Stage(
    "Unitree-Go2-Z1-WBC-Gentle", 10000, {"stand_within": 70.0, "walk_within": 50.0, "walk_height": 0.28},
    "gentle rough ground: TCP targets from the whole bank, standing and walking on cmd_vel",
    {**_TRACK, **_WALK, **_SAFE},
  ),
  2: Stage(
    "Unitree-Go2-Z1-WBC-Rough", 6000, {"stand_within": 70.0, "walk_within": 50.0, "stairs_crossed": 80.0, "walk_height": 0.28},
    "rough terrain and 20 cm stairs, S1's tracking kept, heading hold on turn-rate commands",
    # stairs_turned: % of stair crossings turned past 45° (with the hold, as deployed).
    {**_TRACK, **_WALK, **_SAFE, "stairs_falls_per_min": 0.5, "stairs_turned": 25.0},
    stairs=True,
  ),
}


@dataclass(frozen=True)
class TrainWbcConfig:
  version: int
  """The recipe's version (runs wbc_go2z1_v<version>-<stage>)."""
  start_stage: int = 1
  end_stage: int = max(STAGES)
  from_checkpoint: str | None = None
  """Where a later start_stage begins (default: this version's previous stage)."""
  num_envs: int = 1024
  save_interval: int = 500
  iterations: tuple[int, ...] = ()
  """Override each stage's iterations (tests)."""
  checks: bool = True
  """Stop when a stage fails its pass check (off: record it and go on; tests)."""
  eval_envs: int = 512


def run_name(version: int, stage: int) -> str:
  return f"wbc_go2z1_v{version}-{stage}"


def iteration(model: Path) -> int:
  return int(re.findall(r"\d+", model.stem)[0])


def evaluate(stage: Stage, model: Path, run: Path, eval_envs: int) -> tuple[dict, dict, bool]:
  """A checkpoint's eval: its results, the stage's checks on them and whether all hold."""
  result_path = run / f"eval_{model.stem}.json"
  cmd = [
    sys.executable, "scripts/eval_wbc.py", "--ckpt", str(model), "--task", stage.task,
    "--num-envs", str(eval_envs), "--json-path", str(result_path),
  ]
  if stage.stairs:
    cmd.append("--stairs")
  with open(run / f"eval_{model.stem}.log", "w") as log:
    eval_ok = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode == 0
  results = json.loads(result_path.read_text()) if eval_ok and result_path.exists() else {}
  # [result, bound, passed]; a missing or nan result fails.
  checks = {k: [results.get(k), f">= {least}", results.get(k, -1.0) >= least] for k, least in stage.checks.items()}
  checks |= {k: [results.get(k), f"<= {most}", results.get(k, math.inf) <= most] for k, most in stage.limits.items()}
  return results, checks, eval_ok and all(ok for _, _, ok in checks.values())


def closeness(stage: Stage, results: dict) -> float:
  """Mean of each result over its bound (1 = on it): the lower, the further inside them."""
  ratios = [results[k] / most for k, most in stage.limits.items() if most > 0]
  ratios += [least / max(results[k], 1e-6) for k, least in stage.checks.items()]
  return sum(ratios) / len(ratios)


def main():
  cfg = tyro.cli(TrainWbcConfig, prog=sys.argv[0])
  if not Path("scripts/train.py").exists():
    sys.exit("Run from the unitree_rl_mjlab folder.")
  if cfg.start_stage not in STAGES or cfg.end_stage not in STAGES or cfg.end_stage < cfg.start_stage:
    sys.exit(f"--start-stage / --end-stage: within {list(STAGES)}, start <= end")
  EXPERIMENT.mkdir(parents=True, exist_ok=True)
  summary_path = EXPERIMENT / f"wbc_go2z1_v{cfg.version}.json"
  if summary_path.exists():
    summary = json.loads(summary_path.read_text())
    if cfg.start_stage == 1 or any(s["stage"] >= cfg.start_stage for s in summary["stages"]):
      sys.exit(f"{summary_path} already has these stages: a changed recipe is a new --version.")
  else:
    summary = {"version": cfg.version, "stages": []}

  ckpt = Path(cfg.from_checkpoint) if cfg.from_checkpoint else None
  if ckpt is None and cfg.start_stage > 1:
    prev = [s for s in summary["stages"] if s["stage"] == cfg.start_stage - 1 and s["passed"]]
    if not prev:
      sys.exit(f"--from-checkpoint: no passed stage {cfg.start_stage - 1} in {summary_path}")
    ckpt = Path(prev[-1]["checkpoint"])
  if ckpt is not None and (not ckpt.exists() or ckpt.parent.parent.resolve() != EXPERIMENT.resolve()):
    sys.exit(f"{ckpt}: not a checkpoint in {EXPERIMENT}")

  def save(status):
    summary["status"] = status
    summary_path.write_text(json.dumps(summary, indent=2))

  for n in range(cfg.start_stage, cfg.end_stage + 1):
    stage = STAGES[n]
    iterations = cfg.iterations[n - cfg.start_stage] if cfg.iterations else stage.iterations
    name = run_name(cfg.version, n)
    code = {f: Path(f).read_bytes() for f in CODE}  # as this stage trains with it
    save(f"stage {n} training")
    print(f"[STAGE {n}] {stage.task}: {stage.goal}; {iterations} iterations from {ckpt or 'scratch'}", flush=True)
    # One more than the stage's length, so it ends on a round checkpoint.
    cmd = [
      sys.executable, "scripts/train.py", stage.task,
      f"--env.scene.num-envs={cfg.num_envs}", "--agent.logger=tensorboard", f"--agent.run-name={name}",
      f"--agent.save-interval={cfg.save_interval}", f"--agent.max-iterations={iterations + 1}",
    ]
    if ckpt is not None:
      cmd += [
        "--agent.resume=True", f"--agent.load-run={re.escape(ckpt.parent.name)}$",
        f"--agent.load-checkpoint={re.escape(ckpt.name)}$",
      ]
    t0 = time.time()
    with open(EXPERIMENT / f"{name}_stdout.log", "w") as log:
      code_ok = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode == 0
    runs = sorted(EXPERIMENT.glob(f"*_{name}"))
    run = runs[-1] if runs else None
    # Saved by this stage, newest first (a resumed run also holds its starting checkpoint).
    start = iteration(ckpt) if ckpt else -1
    models = sorted((m for m in run.glob("model_*.pt") if iteration(m) > start), key=iteration, reverse=True) if run else []
    if not code_ok or not models:
      save(f"stopped: stage {n} training failed (see {name}_stdout.log)")
      sys.exit(2)
    (run / "code").mkdir(exist_ok=True)
    for f, data in code.items():  # parent folder kept: two files are env_cfgs.py
      (run / "code" / "__".join(Path(f).parts[-2:])).write_bytes(data)

    tried, evaluated = {}, []
    for new_ckpt in models[:CANDIDATES] if cfg.checks else models[:1]:
      print(f"[STAGE {n}] evaluating {new_ckpt}", flush=True)
      results, checks, passed = evaluate(stage, new_ckpt, run, cfg.eval_envs)
      evaluated.append((new_ckpt, results, checks, passed))
      tried[new_ckpt.name] = [k for k, (_, _, ok) in checks.items() if not ok]
      print(f"[STAGE {n}] {new_ckpt.name} failed: {tried[new_ckpt.name]}", flush=True)
    passing = [e for e in evaluated if e[3]]
    new_ckpt, results, checks, passed = min(passing, key=lambda e: closeness(stage, e[1])) if passing else evaluated[0]
    summary["stages"].append({
      "stage": n, "task": stage.task, "goal": stage.goal, "run": str(run), "from": str(ckpt) if ckpt else None,
      "checkpoint": str(new_ckpt), "train_min": round((time.time() - t0) / 60), "eval": results,
      "checks": checks, "passed": passed, "tried": tried,
    })
    print(f"[STAGE {n}] checks: {checks} -> {'passed' if passed else 'FAILED'}", flush=True)
    if not passed and cfg.checks:
      save(f"stopped: stage {n} failed its pass check")
      sys.exit(1)
    ckpt = new_ckpt
  save("done" if cfg.end_stage == max(STAGES) else f"stage {cfg.end_stage} done")
  print(f"[DONE] {summary_path}", flush=True)


if __name__ == "__main__":
  main()
