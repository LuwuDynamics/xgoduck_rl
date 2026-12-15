"""Measure a StandUp policy against the task's documented target (microduck_standup_env_cfg.py docstring/comments):
standing keyframe with HOME joints at trunk z = XGODUCK_STAND_Z = 0.139 m for XgoDuck (the docstring's 0.12 is MicroDuck's;
the XgoDuck task shifts heights by XGODUCK_STAND_Z - 0.115); past shortfalls (MicroDuck): "converged at z ≈ 0.109", "parks ~0.18 rad
off-HOME (mostly bent knees)", "converged at ~37° back-lean".

  python docker/rocm/eval_standup.py <checkpoint.pt> [envs=512] [steps=400]
Runs the task's play variant (same sim settings as train.sh) for one episode and reports, over the last 100 steps (2 s):
trunk height, tilt from vertical, leg-joint distance from the default (HOME) pose, the share standing (z > 0.11 m and
tilt < 15°), and the time until each robot first stands.
"""

import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-StandUp-Flat-XgoDuck"
ckpt = Path(sys.argv[1])
envs = int(sys.argv[2]) if len(sys.argv) > 2 else 512
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400

cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
agent = load_rl_cfg(TASK)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
robot = env.unwrapped.scene["robot"]
names = list(robot.joint_names)
legs = [i for i, n in enumerate(names) if any(k in n for k in ("hip", "knee", "ankle"))]

z_hist, tilt_hist, dev_hist = [], [], []
first_stand = torch.full((envs,), float("nan"), device="cuda:0")
obs = env.get_observations()
dt = env.unwrapped.step_dt
with torch.inference_mode():
    for t in range(steps):
        obs, _, dones, _ = env.step(policy(obs))
        z = robot.data.root_link_pos_w[:, 2]
        g = robot.data.projected_gravity_b
        tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
        dev = (robot.data.joint_pos[:, legs] - robot.data.default_joint_pos[:, legs]).abs().mean(dim=1)
        standing = (z > 0.11) & (tilt < 15)
        first_stand = torch.where(torch.isnan(first_stand) & standing, torch.full_like(first_stand, t * dt), first_stand)
        if t >= steps - 100:
            z_hist.append(z.clone()); tilt_hist.append(tilt.clone()); dev_hist.append(dev.clone())
        if bool(dones.any()) and t < steps - 1:
            print(f"note: {int(dones.sum())} envs reset at step {t}")
Z, T, D = torch.stack(z_hist), torch.stack(tilt_hist), torch.stack(dev_hist)
stand_frac = ((Z > 0.11) & (T < 15)).float().mean().item()
fs = first_stand[~torch.isnan(first_stand)]
q = lambda x, p: float(torch.quantile(x.flatten().float(), p))
print(f"{ckpt.name}: {envs} envs, last 2 s of a {steps * dt:.0f} s episode")
print(f"  trunk height  median {q(Z, .5):.3f} m (p10 {q(Z, .1):.3f}, p90 {q(Z, .9):.3f}); target 0.139 (XGODUCK_STAND_Z)")
print(f"  tilt          median {q(T, .5):.1f} deg (p90 {q(T, .9):.1f}); past shortfall ~37 deg back-lean")
print(f"  leg joints    median {q(D, .5):.3f} rad mean |q - HOME| (p90 {q(D, .9):.3f}); past shortfall ~0.18 rad off-HOME")
print(f"  standing      {stand_frac:.1%} of robot-steps (z > 0.11 m, tilt < 15 deg)")
print(f"  time to stand median {q(fs, .5) if len(fs) else float('nan'):.2f} s (p90 {q(fs, .9) if len(fs) else float('nan'):.2f}); "
      f"{len(fs)}/{envs} stood at some point")
