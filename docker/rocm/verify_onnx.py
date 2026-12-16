"""Check an exported ONNX policy against the PyTorch checkpoint it came from.

  python docker/rocm/verify_onnx.py <task> <checkpoint.pt> <policy.onnx> [envs=64] [steps=50]
Runs the task's play variant, steps it with the PyTorch policy, and at every step also runs the ONNX file with
onnxruntime (CPU) on the same actor observations. Good: identical shapes and max |torch - onnx| action difference
around 1e-5 or less (float32 rounding).
"""

import sys
from dataclasses import asdict

import numpy as np
import onnxruntime as ort
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

task, ckpt, onnx_file = sys.argv[1:4]
envs = int(sys.argv[4]) if len(sys.argv) > 4 else 64
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 50

cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = envs
cfg.sim.mujoco.jacobian, cfg.sim.njmax, cfg.sim.ls_parallel = "dense", 512, False
agent = load_rl_cfg(task)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

sess = ort.InferenceSession(onnx_file, providers=["CPUExecutionProvider"])
inputs = sess.get_inputs()
print("onnx inputs:", [(i.name, i.shape) for i in inputs], "outputs:", [(o.name, o.shape) for o in sess.get_outputs()])
meta = sess.get_modelmeta().custom_metadata_map
print("onnx metadata keys:", sorted(meta)[:12])

obs = env.get_observations()
group = next(k for k in ("actor", "policy") if k in obs.keys())
worst = 0.0
with torch.inference_mode():
    for _ in range(steps):
        act = policy(obs)
        x = obs[group].detach().cpu().numpy().astype(np.float32)
        # the export takes one robot per call (batch 1), as on the real robot
        out = np.concatenate([sess.run(None, {inputs[0].name: x[i:i + 1]})[0] for i in range(x.shape[0])])
        worst = max(worst, float(np.abs(out - act.cpu().numpy()).max()))
        obs, _, _, _ = env.step(act)
print(f"{onnx_file}: obs group '{group}' {tuple(x.shape)}, actions {tuple(out.shape)}, "
      f"max |torch - onnx| over {steps} steps x {envs} envs: {worst:.2e}")
