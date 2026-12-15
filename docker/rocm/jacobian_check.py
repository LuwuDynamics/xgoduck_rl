"""Dense vs sparse mass matrix/Jacobian in MuJoCo Warp for the training robot: same physics, and which is faster?

The Velocity task uses the backlash robot (robot_walk_backlash.xml, nv 34). MuJoCo's jacobian "auto" picks sparse above
nv 32, so training runs MuJoCo Warp's sparse path. Dense vs sparse is a choice of linear-algebra layout, not of
physics. This steps two copies of the robot on a floor (1,024 worlds, random joint velocities and motor targets) with
sparse, again with sparse (baseline), and with dense; compares qpos after 1, 10, 100 steps and times STEPS steps.

  docker run ... -e HIP_VISIBLE_DEVICES=1 -v "$PWD:/work" xgoduck-rocm:0.1 python docker/rocm/jacobian_check.py
"""

import pathlib
import time

import mujoco
import numpy as np
import warp as wp

import mjlab_microduck
import mujoco_warp as mjw

STEPS, NWORLD, CHECK = 300, 1024, (1, 10, 100)
spec = mujoco.MjSpec.from_file(
    str(pathlib.Path(mjlab_microduck.__file__).parent / "robot/xgoduck/robot_walk_backlash.xml"))
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
models = {}
for name, jac in (("sparse", mujoco.mjtJacobian.mjJAC_SPARSE), ("dense", mujoco.mjtJacobian.mjJAC_DENSE)):
    spec.option.jacobian = jac
    models[name] = spec.compile()
m0 = models["sparse"]
d0 = mujoco.MjData(m0)
mujoco.mj_forward(m0, d0)
rng = np.random.default_rng(0)
qvel = rng.normal(0, 0.5, (NWORLD, m0.nv)).astype(np.float32)
ctrl = rng.uniform(m0.actuator_ctrlrange[:, 0], m0.actuator_ctrlrange[:, 1], (NWORLD, m0.nu)).astype(np.float32)


def run(name):
    m = models[name]
    d = mujoco.MjData(m)
    d.qpos[:] = d0.qpos
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=NWORLD)
    print(f"{name}: is_sparse {mw.is_sparse}, nv {m.nv}")
    dw.qvel.assign(qvel)
    dw.ctrl.assign(ctrl)
    snaps = {}
    for i in range(1, max(CHECK) + 1):
        mjw.step(mw, dw)
        if i in CHECK:
            snaps[i] = dw.qpos.numpy().copy()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        mjw.step(mw, dw)
    wp.synchronize()
    return snaps, time.perf_counter() - t0


a, ta = run("sparse")
b, tb = run("sparse")
c, tc = run("dense")
for i in CHECK:
    dab, dac = np.abs(a[i] - b[i]), np.abs(a[i] - c[i])
    print(f"after {i:>3} steps: sparse vs sparse max {dab.max():.2e} | sparse vs dense max {dac.max():.2e} "
          f"mean {dac.mean():.2e} ({(dac.max(axis=1) > 1e-3).sum()} worlds > 1e-3)")
print(f"{STEPS} steps x {NWORLD} worlds: sparse {ta:.2f} s / {tb:.2f} s, dense {tc:.2f} s")
