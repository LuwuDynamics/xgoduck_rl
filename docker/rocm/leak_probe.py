"""Which code keeps Warp arrays alive? Records the creation stack of every Warp array, steps the task (random
actions), and prints the creation sites of arrays created after warm-up that are still alive, by total bytes.

  python docker/rocm/leak_probe.py <task> [envs=4096] [warm=120] [steps=240]
"""
import collections
import sys
import traceback
import weakref

import torch
import warp as wp
from warp._src import types as wtypes

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

task = sys.argv[1]
envs = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
warm = int(sys.argv[3]) if len(sys.argv) > 3 else 120
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 240

live = {}
tracking = {"on": False}
orig_init = wtypes.array.__init__


def init(self, *a, **k):
    orig_init(self, *a, **k)
    if tracking["on"] and getattr(self, "device", None) is not None and self.device.is_cuda and self.ptr and getattr(self, "deleter", None) is not None:
        st = [f for f in traceback.extract_stack()[:-1] if "/warp/" not in f.filename]
        key = " <- ".join(f"{f.filename.split('site-packages/')[-1]}:{f.lineno} {f.name}" for f in st[-4:][::-1])
        live[id(self)] = (key, self.capacity)
        weakref.finalize(self, live.pop, id(self), None)


wtypes.array.__init__ = init
cfg = load_env_cfg(task)
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.reset()
n = env.action_manager.total_action_dim
for _ in range(warm):
    env.step(torch.empty(envs, n, device="cuda:0").uniform_(-1, 1))
tracking["on"] = True
for _ in range(steps):
    env.step(torch.empty(envs, n, device="cuda:0").uniform_(-1, 1))
wp.synchronize()
agg = collections.defaultdict(lambda: [0, 0])
for key, cap in list(live.values()):
    agg[key][0] += 1
    agg[key][1] += cap
print(f"live Warp arrays created during {steps} steps after {warm} warm-up steps: {sum(v[0] for v in agg.values())}, "
      f"{sum(v[1] for v in agg.values()) / 2**20:.0f} MiB")
for key, (cnt, by) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:8]:
    print(f"  {by / 2**20:8.1f} MiB in {cnt:6d} arrays  {key[:400]}")
