"""Physics snapshot of the training robot, to compare images or simulator versions (same inputs every run).

The backlash robot (robot_walk_backlash.xml, nv 34, the Velocity task's robot) on a floor, 1,024 worlds with seeded
random joint velocities and motor targets, dense Jacobian (as trained). Saves qpos after 1, 10 and 100 steps and the
time for 300 more steps.

  python docker/rocm/physics_snapshot.py save logs/snap-a.npz       (inside an image)
  python docker/rocm/physics_snapshot.py compare logs/snap-a.npz logs/snap-b.npz [logs/snap-a2.npz]
    the optional third file is a rerun of the first: its difference is the run-to-run noise to compare against.
"""

import sys
import time

import numpy as np

CHECK, STEPS, NWORLD = (1, 10, 100), 300, 1024


def save(path):
    import pathlib

    import mujoco
    import warp as wp

    import mjlab_microduck
    import mujoco_warp as mjw

    spec = mujoco.MjSpec.from_file(
        str(pathlib.Path(mjlab_microduck.__file__).parent / "robot/xgoduck/robot_walk_backlash.xml"))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    spec.option.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    qvel = rng.normal(0, 0.5, (NWORLD, m.nv)).astype(np.float32)
    ctrl = rng.uniform(m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1], (NWORLD, m.nu)).astype(np.float32)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=NWORLD)
    dw.qvel.assign(qvel)
    dw.ctrl.assign(ctrl)
    out = {}
    for i in range(1, max(CHECK) + 1):
        mjw.step(mw, dw)
        if i in CHECK:
            out[f"qpos{i}"] = dw.qpos.numpy().copy()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        mjw.step(mw, dw)
    wp.synchronize()
    out["seconds"] = np.array(time.perf_counter() - t0)
    np.savez(path, **out)
    print(f"saved {path}: {STEPS} steps x {NWORLD} worlds in {float(out['seconds']):.2f} s, "
          f"NaN {any(np.isnan(v).any() for k, v in out.items() if k.startswith('qpos'))}")


def compare(a, b, a2=None):
    A, B = np.load(a), np.load(b)
    A2 = np.load(a2) if a2 else None
    for i in CHECK:
        k = f"qpos{i}"
        dab = np.abs(A[k] - B[k])
        line = f"after {i:>3} steps: {b} vs {a}: max {dab.max():.2e}, worlds > 1e-3: {(dab.max(axis=1) > 1e-3).sum()}"
        if A2 is not None:
            daa = np.abs(A[k] - A2[k])
            line += f" | rerun noise max {daa.max():.2e}, worlds > 1e-3: {(daa.max(axis=1) > 1e-3).sum()}"
        print(line)
    print(f"time for {STEPS} steps: {a} {float(A['seconds']):.2f} s, {b} {float(B['seconds']):.2f} s")


if __name__ == "__main__":
    save(sys.argv[2]) if sys.argv[1] == "save" else compare(*sys.argv[2:])
