"""Headless video of a trained policy (mjlab's `play` always opens a viewer, which fails without a display).

Same setup as mjlab 1.3.0's play script (play variant of the task, the task's runner, VideoRecorder), with the training
simulator settings of train.sh (dense Jacobian, njmax 512, sequential line search), then a plain policy loop.

  python docker/rocm/play_video.py <task> <checkpoint.pt> [steps=400] [num_envs=4]
Writes <checkpoint dir>/videos/play/*.mp4 (one video of all envs side by side, as mjlab records it).
"""

import sys
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab_microduck.tasks  # noqa: F401  registers the tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.wrappers import VideoRecorder

task, ckpt = sys.argv[1], Path(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
num_envs = int(sys.argv[4]) if len(sys.argv) > 4 else 4

env_cfg = load_env_cfg(task, play=True)
agent_cfg = load_rl_cfg(task)
env_cfg.scene.num_envs = num_envs
env_cfg.sim.mujoco.jacobian = "dense"
env_cfg.sim.njmax = 512
env_cfg.sim.ls_parallel = False
# camera close on the robot (the task default is 5 m away at 320x240: the ~25 cm robot is a few pixels)
v = env_cfg.viewer
v.origin_type = type(v).OriginType.ASSET_BODY
v.entity_name, v.body_name = "robot", v.body_name or "trunk_base"
v.distance, v.elevation, v.azimuth = 0.8, -20.0, 135.0
v.width, v.height = 640, 480
env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0", render_mode="rgb_array")
env = VideoRecorder(env, video_folder=ckpt.parent / "videos" / "play", step_trigger=lambda s: s == 0,
                    video_length=steps, disable_logger=True)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device="cuda:0")
runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

obs = env.get_observations()
with torch.inference_mode():
    for _ in range(steps + 1):
        obs, _, _, _ = env.step(policy(obs))
env.close()
print("videos:", sorted(str(p) for p in (ckpt.parent / "videos" / "play").glob("*.mp4")))
