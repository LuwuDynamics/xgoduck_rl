"""Does the AMD mujoco_warp fork's own graph mode (WP_HIP_GRAPH_ENABLE=1) change the physics?

Its step() capture runs a fixed solver iteration budget tuned during warmup ("if the selected budget is below what the
step actually needed the solve is silently truncated"). This steps two identical copies of the XgoDuck scene (1,024
worlds, random joint velocities and motor targets so contacts and the solver have work) for STEPS steps, one with the
mode off and one with it on, and compares qpos. Also prints the solver's iteration count with the mode off.

  docker run ... -e HIP_VISIBLE_DEVICES=1 -v "$PWD:/work" xgoduck-rocm:0.1 python docker/rocm/hipgraph_check.py
"""

import os
import pathlib
import time

import mujoco
import numpy as np
import warp as wp

import mjlab_microduck
import mujoco_warp as mjw

STEPS, NWORLD = 500, 1024
scene = pathlib.Path(mjlab_microduck.__file__).parent / "robot/xgoduck/scene_walk.xml"
m = mujoco.MjModel.from_xml_path(str(scene))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
rng = np.random.default_rng(0)
qvel = rng.normal(0, 0.5, (NWORLD, m.nv)).astype(np.float32)
lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
ctrl = rng.uniform(lo, hi, (NWORLD, m.nu)).astype(np.float32)


CHECK = (1, 10, 100, STEPS)


def run(graph: bool, count_iters: bool = False):
    os.environ["WP_HIP_GRAPH_ENABLE"] = "1" if graph else "0"
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=NWORLD)
    dw.qvel.assign(qvel)
    dw.ctrl.assign(ctrl)
    snaps, niter = {}, []
    wp.synchronize()
    t0 = time.perf_counter()
    for i in range(1, STEPS + 1):
        mjw.step(mw, dw)
        if count_iters:
            niter.append(int(dw.solver_niter.numpy().max()))
        if i in CHECK and not count_iters:
            wp.synchronize()
            t_pause = time.perf_counter()
            snaps[i] = dw.qpos.numpy().copy()
            t0 += time.perf_counter() - t_pause  # snapshot time not counted
    wp.synchronize()
    return snaps, niter, time.perf_counter() - t0


_, niter, _ = run(False, count_iters=True)
print(f"model opt.iterations {m.opt.iterations}; solver iterations used with the mode off (max over worlds, per step): "
      f"median {int(np.median(niter))}, max {max(niter)}")
a, _, t_a = run(False)
b, _, t_b = run(False)
g, _, t_g = run(True)
for i in CHECK:
    dab, dag = np.abs(a[i] - b[i]), np.abs(a[i] - g[i])
    print(f"after {i:>3} steps: off vs off max {dab.max():.2e} ({(dab.max(axis=1) > 1e-3).sum()} worlds > 1e-3) | "
          f"off vs graph max {dag.max():.2e} mean {dag.mean():.2e} ({(dag.max(axis=1) > 1e-3).sum()} worlds > 1e-3), "
          f"NaN {np.isnan(g[i]).any()}")
print(f"time for {STEPS} steps x {NWORLD} worlds: off {t_a:.2f} s / {t_b:.2f} s, graph mode {t_g:.2f} s")
