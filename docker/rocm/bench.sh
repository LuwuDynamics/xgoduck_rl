#!/usr/bin/env bash
# Throughput of xgoduck training on one AMD GPU (step 4 of the AMD plan).
#   docker/rocm/bench.sh <num-envs> [iterations] [extra docker -e options...]
#   e.g. docker/rocm/bench.sh 4096 20 -e WP_HIP_GRAPH_ENABLE=1
# Runs `train Mjlab-Velocity-Flat-XgoDuck` in the image on CARD (default 1 = HIP_VISIBLE_DEVICES; zaphod's card 1 on
# the OCuLink dock has no PCIe atomics and cannot run MuJoCo Warp), samples the card's memory every second, and prints:
# mean iteration time and steps/s over iterations 5+ (the first ones compile kernels), peak card memory, last reward.
# Log: ~/.cache/xgoduck/bench-<envs>-<time>.log
set -euo pipefail
ENVS=${1:?num-envs}; ITERS=${2:-20}; shift $(( $# >= 2 ? 2 : 1 ))
CARD=${CARD:-1}; PCI=${PCI:-0000:0b:00.0}; TASK=${TASK:-Mjlab-Velocity-Flat-XgoDuck}
IMAGE=${IMAGE:-xgoduck-rocm:0.1}  # e.g. xgoduck-rocm10:0.1; each image keeps its own kernel cache
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LOG=~/.cache/xgoduck/bench-$ENVS-$(date +%H%M%S).log
KCACHE=${KCACHE:-~/.cache/xgoduck/warp-kcache-${IMAGE//[:\/]/-}}  # set KCACHE when compile options differ (the cache key ignores them)
mkdir -p "$KCACHE" "$REPO/logs"
VRAM=/sys/bus/pci/devices/$PCI/mem_info_vram_used
base=$(( $(cat $VRAM) / 1048576 )); peak=$base
# numeric groups: the ROCm 10.2 image's plain Ubuntu base has no "render" group
docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  -e HIP_VISIBLE_DEVICES=$CARD "$@" -v "$REPO:/work" -v "$KCACHE:/root/.cache/warp" \
  "$IMAGE" train "$TASK" --env.scene.num-envs "$ENVS" --agent.max-iterations "$ITERS" \
  --agent.logger tensorboard ${TRAIN_ARGS:-} > "$LOG" 2>&1 & pid=$!
# constraint-buffer overflows (dropped constraints change the physics) are printed by the simulator kernels
t0=$(date +%s)
while kill -0 $pid 2>/dev/null; do v=$(( $(cat $VRAM) / 1048576 )); (( v > peak )) && peak=$v; sleep 1; done
wait $pid && rc=0 || rc=$?
python3 - "$LOG" "$ENVS" "$rc" "$base" "$peak" "$(( $(date +%s) - t0 ))" "$*" <<'EOF'
import re, sys
log, envs, rc, base, peak, wall, extra = sys.argv[1:]
t = open(log, errors="replace").read()
its = [float(x) for x in re.findall(r"Iteration time: ([\d.]+)s", t)]
sps = [float(x) for x in re.findall(r"Steps per second: ([\d.]+)", t)]
rew = re.findall(r"Mean reward: ([-\d.]+)", t)
ep = re.findall(r"Mean episode length: ([-\d.]+)", t)
overflow = t.count("overflow")
st = its[5:] or its; ss = sps[5:] or sps
col = [float(x) for x in re.findall(r"Collection time: ([\d.]+)s", t)][5:]
lrn = [float(x) for x in re.findall(r"Learning time: ([\d.]+)s", t)][5:]
print(f"{__import__('os').environ.get('IMAGE','xgoduck-rocm:0.1')} envs {envs} {extra or '(defaults)'}: exit {rc}, iterations {len(its)}, "
      f"iteration {sum(st)/max(1,len(st)):.2f} s (simulation {sum(col)/max(1,len(col)):.2f}, learning {sum(lrn)/max(1,len(lrn)):.2f}), {sum(ss)/max(1,len(ss)):,.0f} steps/s (iterations 5+), "
      f"card memory +{int(peak)-int(base):,} MiB (peak {int(peak):,} MiB), reward {rew[0] if rew else '?'} -> {rew[-1] if rew else '?'}, "
      f"episode length {ep[-1] if ep else '?'}, overflow warnings {overflow}, wall {wall} s, log {log}")
EOF
