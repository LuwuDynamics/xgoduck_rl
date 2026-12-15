"""How many constraint rows (nefc) and contacts do worlds really use in a training task?

Steps the task's real environment (mjlab ManagerBasedRlEnv, TASK, ENVS worlds) with random actions in the action range
(robots fall and flail: a contact-heavy case) for STEPS environment steps, including resets, and records the largest
nefc and contact count of any world. Used to pick an njmax that never overflows.

  python docker/rocm/nefc_probe.py [TASK] [ENVS] [STEPS] [extra tyro-style overrides are not supported]
"""

import sys

import torch

import mjlab_microduck.tasks  # noqa: F401  registers the tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

TASK = sys.argv[1] if len(sys.argv) > 1 else "Mjlab-Velocity-Flat-XgoDuck"
ENVS = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 300

cfg = load_env_cfg(TASK)
cfg.scene.num_envs = ENVS
cfg.sim.mujoco.jacobian = "dense"
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.reset()
data = env.sim.data
wp_data = env.sim._wp_data
print(f"{TASK}: {ENVS} envs, njmax {wp_data.njmax}, nconmax {cfg.sim.nconmax}, iterations {cfg.sim.mujoco.iterations}")
max_nefc = max_ncon = 0
hist = torch.zeros(64, dtype=torch.long)
nact = env.action_manager.total_action_dim
for i in range(STEPS):
    act = torch.empty(ENVS, nact, device="cuda:0").uniform_(-1.0, 1.0) * (1.0 + 2.0 * (i % 50 < 10))
    env.step(act)
    nefc = torch.as_tensor(wp_data.nefc.numpy())
    max_nefc = max(max_nefc, int(nefc.max()))
    hist += torch.bincount((nefc // 16).clamp(max=63), minlength=64)
    ncon = int(wp_data.nacon.numpy()[0]) if hasattr(wp_data, "nacon") else -1
    max_ncon = max(max_ncon, ncon)
top = [(16 * k, int(c)) for k, c in enumerate(hist.tolist()) if c][-6:]
print(f"after {STEPS} steps: max nefc in any world {max_nefc} (njmax {wp_data.njmax}); largest bins (rows>=, world-steps): "
      f"{top}; max total contacts {max_ncon}")
