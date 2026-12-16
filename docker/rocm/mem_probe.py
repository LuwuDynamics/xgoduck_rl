"""Where does memory grow during a task? Steps the task's training env with random actions (no learning) and prints
PyTorch's allocated/reserved memory, Warp's memory pool and the card's used VRAM every N env steps.

  python docker/rocm/mem_probe.py <task> [envs=4096] [steps=2400] [every=240]
"""
import os
import sys

import torch
import warp as wp

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

task = sys.argv[1]
envs = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2400
every = int(sys.argv[4]) if len(sys.argv) > 4 else 240
cfg = load_env_cfg(task)
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.reset()
vram = "/sys/class/drm/card{}/device/mem_info_vram_used"
dev = wp.get_device("cuda:0")


def report(i):
    pool = wp.get_mempool_used_mem_current(dev) / 2**20 if hasattr(wp, "get_mempool_used_mem_current") else -1
    free, total = torch.cuda.mem_get_info()
    print(f"step {i:>5}: torch alloc {torch.cuda.memory_allocated() / 2**20:8.0f} MiB, reserved "
          f"{torch.cuda.memory_reserved() / 2**20:8.0f} MiB, warp pool {pool:8.0f} MiB, card used "
          f"{(total - free) / 2**20:8.0f} MiB", flush=True)


n = env.action_manager.total_action_dim
report(0)
for i in range(1, steps + 1):
    env.step(torch.empty(envs, n, device="cuda:0").uniform_(-1, 1))
    if i % every == 0:
        report(i)
