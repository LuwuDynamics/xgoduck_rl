"""Step 1 checks for the ROCm image (needs a GPU, a few hundred MB of card memory).

  docker run --rm --device /dev/kfd --device /dev/dri --group-add video --group-add render \
    -v "$PWD:/work" xgoduck-rocm:0.1 python docker/rocm/check.py

Good: Warp and torch list the AMD GPUs; a torch tensor changed by a Warp kernel (zero copy) has the right values in
torch; the XgoDuck tasks are registered; MuJoCo Warp builds the XgoDuck model on the GPU and steps it. Prints OK/FAIL
per check and exits non-zero on any FAIL.
"""

import sys

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)


import warp as wp  # noqa: E402
from mjlab_microduck.amd_graphs import _hip_runtime  # noqa: E402

wp.init()
gpus = [d for d in wp.get_cuda_devices()]
check("warp sees AMD GPUs", bool(gpus) and _hip_runtime() is not None,
      f"HIP {_hip_runtime()}, " + "; ".join(f"{d.alias} {d.name} {d.arch}" for d in gpus))

import torch  # noqa: E402

n = torch.cuda.device_count()
check("torch sees AMD GPUs", n == len(gpus) and torch.version.hip is not None,
      f"HIP {torch.version.hip}, " + "; ".join(torch.cuda.get_device_name(i) for i in range(n)))


@wp.kernel
def add_one(a: wp.array(dtype=wp.float32)):
    i = wp.tid()
    a[i] = a[i] + 1.0


t = torch.arange(1024, dtype=torch.float32, device="cuda:0")
a = wp.from_torch(t)
wp.launch(add_one, dim=t.numel(), inputs=[a], device=a.device)
wp.synchronize_device(a.device)
back = wp.to_torch(a)
check("torch <-> warp zero copy", a.ptr == t.data_ptr() and back.data_ptr() == t.data_ptr()
      and torch.equal(t, torch.arange(1, 1025, dtype=torch.float32, device="cuda:0")),
      f"same pointer {a.ptr == t.data_ptr()}, values {t[:3].tolist()}...{t[-1].item()}")

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import mjlab  # noqa: E402

import mjlab_microduck.tasks  # noqa: E402,F401  registers the tasks
from mjlab.tasks import registry  # noqa: E402

names = sorted(n for n in (getattr(registry, "_REGISTRY", None) or getattr(registry, "_registry", {}) or {})
               if "Duck" in n)
if not names:
    names = sorted(n for n in registry.list_tasks() if "Duck" in n) if hasattr(registry, "list_tasks") else []
check("XgoDuck tasks registered", any("XgoDuck" in n for n in names), f"{len(names)}: {', '.join(names)}")

from pathlib import Path  # noqa: E402

import mjlab_microduck  # noqa: E402

scene = Path(mjlab_microduck.__file__).parent / "robot/xgoduck/scene_walk.xml"  # robot + floor
m = mujoco.MjModel.from_xml_path(str(scene))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
with wp.ScopedDevice("cuda:0"):
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=64)
    for _ in range(100):
        mjw.step(mw, dw)
    wp.synchronize()
    qpos = dw.qpos.numpy()
for _ in range(100):
    mujoco.mj_step(m, d)
diff = float(abs(qpos[0] - d.qpos).max())
check("mujoco_warp steps the XgoDuck scene", qpos.shape[0] == 64 and bool((qpos == qpos).all()) and diff < 1e-2,
      f"mujoco {mujoco.__version__}, nq {m.nq}, 64 worlds x 100 steps, max |GPU - CPU mujoco| after 100 steps {diff:.2e}")

print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
