#!/usr/bin/env bash
# Train xgoduck on one AMD GPU with the settings measured on a Radeon AI PRO R9700 (zaphod, 2026-12-15).
#   docker/rocm/train.sh <task> [more train options...]
#   e.g. docker/rocm/train.sh Mjlab-StandUp-Flat-XgoDuck
#        docker/rocm/train.sh Mjlab-Velocity-Flat-XgoDuck --agent.max-iterations 2000
# Runs in the foreground; logs (TensorBoard, checkpoints) go to logs/ in this repository, the console to logs/console/.
#
# Settings (each measured: same physics within rerun noise unless said otherwise):
#   --env.sim.mujoco.jacobian dense   the backlash robot has nv 34, just above "auto"'s sparse cut-off of 32; dense is
#                                     the same physics and +49% faster here
#   --env.sim.njmax $NJMAX (512)      constraint rows reserved per world (mjlab: 1,500). Measured on flat ground: at most
#                                     64, also with random flailing; many kernels loop over all reserved rows (+7%).
#                                     Overflows print "nefc overflow". Other tasks: measure with nefc_probe.py and set
#                                     NJMAX to >= 4x the maximum (the fused solver needs <= 512, else it is skipped)
#   --env.sim.ls-parallel False       sequential line search: MuJoCo's own and the only one since MuJoCo Warp 3.10; needed
#                                     by the fork's fused solver. Changes trajectories (both valid; chosen 2026-12-15)
#   HIPRTC_COMPILE_OPTIONS_APPEND=-mwavefrontsize64   every kernel in 64-lane mode: the fused solver and the
#                                     wavefront Cholesky of the perf branch are written for 64 lanes (MI300); in the
#                                     R9700's default 32-lane mode they give NaN. +16% with the fused solver
#   MJW_LAUNCH_CACHE=0                the perf branch's launch cache keeps every recorded launch's arrays alive;
#                                     set_const_0 makes fresh temporaries per call, so with frequent resets (rough
#                                     terrain) Warp's pool grew ~3 MB per env step until the card was full. Off: no
#                                     leak, speed the same (flat 32,809 vs 33,166 steps/s), 1.9 GB less memory
#   GPU graphs off (default)          slower than plain launches on this stack (graph_check.py)
# Card: CARD (default 1 = zaphod's card 2 in the x16 slot; card 1 on the OCuLink dock has no PCIe atomics and cannot
# run MuJoCo Warp). Image: IMAGE (default xgoduck-rocm10:0.2). Training mode first (`lab training-mode on --only zaphod`).
set -euo pipefail
TASK=${1:?task, e.g. Mjlab-StandUp-Flat-XgoDuck}; shift
CARD=${CARD:-1}; IMAGE=${IMAGE:-xgoduck-rocm10:0.2}; ENVS=${ENVS:-4096}; NJMAX=${NJMAX:-512}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
KCACHE=~/.cache/xgoduck/kc-${IMAGE//[:\/]/-}-w64   # own cache: Warp's cache key ignores the 64-lane option
mkdir -p "$KCACHE" "$REPO/logs/console"
CONSOLE="$REPO/logs/console/$(date +%Y-%m-%d_%H%M%S)-$TASK.log"
echo "training $TASK on HIP device $CARD (1 = zaphod card 2, x16 slot) with $IMAGE, $ENVS envs; console: $CONSOLE"
docker run --rm --name "xgoduck-train-$(date +%H%M%S)" --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  -e HIP_VISIBLE_DEVICES="$CARD" -e HIPRTC_COMPILE_OPTIONS_APPEND=-mwavefrontsize64 -e MJW_LAUNCH_CACHE=0 \
  -v "$REPO:/work" -v "$KCACHE:/root/.cache/warp" "$IMAGE" \
  train "$TASK" --env.scene.num-envs "$ENVS" --agent.logger tensorboard \
  --env.sim.mujoco.jacobian dense --env.sim.njmax "$NJMAX" --env.sim.ls-parallel False "$@" 2>&1 | tee "$CONSOLE"
