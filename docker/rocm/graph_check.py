"""Can MuJoCo Warp's step be captured as a GPU graph on HIP, and does replaying it give the same physics?

Training-like settings: backlash robot on a floor, dense Jacobian, sequential line search (ls_parallel False), njmax 512,
1,024 worlds with seeded random joint velocities and motor targets. Run A steps normally; run B does one normal step
(lazy allocations), hides the AMD fork's extra streams, captures one step with wp.ScopedCapture and replays it. Compares
qpos after 10 and 100 steps (plus a rerun of A for the noise level) and times 300 steps each way.

  python docker/rocm/graph_check.py
"""

import pathlib
import time

import mujoco
import numpy as np
import warp as wp

import mjlab_microduck
import mujoco_warp as mjw

NWORLD, CHECK, STEPS = 1024, (10, 100), 300
spec = mujoco.MjSpec.from_file(
    str(pathlib.Path(mjlab_microduck.__file__).parent / "robot/xgoduck/robot_walk_backlash.xml"))
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
spec.option.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
spec.option.iterations, spec.option.ls_iterations = 10, 20  # mjlab's velocity task
m = spec.compile()
d0 = mujoco.MjData(m)
mujoco.mj_forward(m, d0)
rng = np.random.default_rng(0)
qvel = rng.normal(0, 0.5, (NWORLD, m.nv)).astype(np.float32)
ctrl = rng.uniform(m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1], (NWORLD, m.nu)).astype(np.float32)


import os

LS_PARALLEL = os.environ.get("LS_PARALLEL", "0") == "1"  # LS_PARALLEL=1: also run the parallel line search (no graph)


def run(graph, ls_parallel=False):
    mw = mjw.put_model(m)
    mw.opt.ls_parallel = ls_parallel
    dw = mjw.put_data(m, d0, nworld=NWORLD, njmax=512)
    dw.qvel.assign(qvel)
    dw.ctrl.assign(ctrl)
    mjw.step(mw, dw)  # step 1 normally in both runs (lazy allocations)
    g = None
    if graph:
        for attr in ("_stream_collision", "_stream_secondary", "_stream_cg", "_stream_obs"):
            if hasattr(dw, attr):
                delattr(dw, attr)
        with wp.ScopedCapture() as cap:
            mjw.step(mw, dw)
        g = cap.graph
    snaps = {}
    wp.synchronize()
    t0 = time.perf_counter()
    for i in range(2, max(CHECK) + STEPS + 1):
        wp.capture_launch(g) if graph else mjw.step(mw, dw)
        if i in CHECK:
            wp.synchronize()
            snaps[i] = dw.qpos.numpy().copy()
        if i == max(CHECK):
            wp.synchronize()
            t0 = time.perf_counter()
    wp.synchronize()
    return snaps, time.perf_counter() - t0


if LS_PARALLEL:
    a, _ = run(False)
    a2, _ = run(False)
    p, _ = run(False, ls_parallel=True)
    for i in CHECK:
        dap, daa = np.abs(a[i] - p[i]), np.abs(a[i] - a2[i])
        print(f"after {i:>3} steps: parallel vs sequential line search max {dap.max():.2e} "
              f"({(dap.max(axis=1) > 1e-3).sum()} worlds > 1e-3) | rerun noise max {daa.max():.2e} "
              f"({(daa.max(axis=1) > 1e-3).sum()} worlds)")
    raise SystemExit
a, ta = run(False)
a2, _ = run(False)
b, tb = run(True)
for i in CHECK:
    dab, daa = np.abs(a[i] - b[i]), np.abs(a[i] - a2[i])
    print(f"after {i:>3} steps: graph vs normal max {dab.max():.2e} ({(dab.max(axis=1) > 1e-3).sum()} worlds > 1e-3), "
          f"NaN {np.isnan(b[i]).any()} | rerun noise max {daa.max():.2e} ({(daa.max(axis=1) > 1e-3).sum()} worlds)")
print(f"{STEPS} steps x {NWORLD} worlds: normal {ta:.2f} s, graph replay {tb:.2f} s")
