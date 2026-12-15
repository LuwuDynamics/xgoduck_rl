# xgoduck_rl on AMD GPUs (ROCm). Same packages as uv.lock, with the CUDA-only ones swapped for AMD builds:
#   torch 2.9.1 + triton 3.5.1 + torchvision 0.24.0 built for ROCm 7.2 (AMD's repo.radeon.com; uv.lock: torch 2.9.1)
#   Warp: AMD-Ecosystem/warp v1.16.1-amd0 (NVIDIA Warp 1.16.1 ported to HIP; the R9700 is in its tested list),
#         built here for the GPU targets in HIP_ARCH (uv.lock: warp-lang 1.12.0; mjlab 1.3.0 needs >= 1.12.0)
#   MuJoCo Warp: AMD-Ecosystem/mujoco_warp amd-integration 6b6f5c9a = 3.8.1+amd0 (uv.lock: mujoco-warp 3.8.1)
# Recipe after that fork's docker/rocm/Dockerfile (ROCm 7.2, torch 2.9.1, Warp from source).
#
#   docker build -t xgoduck-rocm:0.1 -f docker/rocm/Dockerfile .
#   docker run --rm -it --device /dev/kfd --device /dev/dri --group-add video --group-add render \
#     -v "$PWD/logs:/work/logs" xgoduck-rocm:0.1 train Mjlab-Velocity-Flat-XgoDuck --env.scene.num-envs 4096
# Pick a card with HIP_VISIBLE_DEVICES=<n> (-e); `python -c "import warp; warp.init()"` lists them.
FROM rocm/dev-ubuntu-24.04:7.2-complete@sha256:86e11093b4a7ec2a79b1b6701d10e840a6994f21c7e05929b51eb9be361c683a

# gfx1201 = Radeon AI PRO R9700 / RX 9070 family; gfx1151 = Ryzen AI Max (Strix Halo), add it for marvin
# (comma-separated). Each target compiles one after the other: warp/native/reduce.cu alone took ~1 h 50 min per target
# on zaphod's Ryzen 9 3900X (one core; ROCm 7.2's compiler).
ARG HIP_ARCH=gfx1201
ARG WARP_TAG=v1.16.1-amd0
ARG WARP_COMMIT=27b3dd28eda1da3b7406bddd345307cec75825e8
ARG MJWARP_COMMIT=6b6f5c9adcaea72ee0bb4906d1a1de630df47353
ARG ROCM_WHL=https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2

ENV DEBIAN_FRONTEND=noninteractive \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    ROCM_PATH=/opt/rocm \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/rocm/bin:$PATH \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      git git-lfs python3-venv python3-dev build-essential ca-certificates libosmesa6 libegl1 libgl1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv && pip install --upgrade "pip==25.3"

# PyTorch for ROCm 7.2 (exact wheels; their own dependencies come from PyPI).
RUN pip install \
      "${ROCM_WHL}/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl" \
      "${ROCM_WHL}/triton-3.5.1%2Brocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl" \
      "${ROCM_WHL}/torchvision-0.24.0%2Brocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl"

# Warp for AMD GPUs, from the tagged source (the release wheels need ROCm 10.2; this image is ROCm 7.2 like torch).
# One patch: ROCm 7.2's compiler reports both gfx11 and gfx12 WMMA builtins on gfx12 GPUs, so the tagged source defines
# two matrix-multiply specialisations for gfx1201 and does not compile; the patch picks the family by __GFX12__.
COPY docker/rocm/warp-rocm72-gfx12-wmma.patch /opt/src/
RUN git -c advice.detachedHead=false clone -q --depth 1 --branch ${WARP_TAG} https://github.com/AMD-Ecosystem/warp /opt/src/warp \
    && test "$(git -C /opt/src/warp rev-parse HEAD)" = "${WARP_COMMIT}" \
    && git -C /opt/src/warp apply /opt/src/warp-rocm72-gfx12-wmma.patch \
    && cd /opt/src/warp && python build_lib.py --hip-arch=${HIP_ARCH} --jobs "$(nproc)"
# Separate step, so a failure here does not throw away the hours of compiling above. Editable like AMD's own recipe:
# a regular `pip install` fails because setup.py adds "+rocm7.2.amd0" to the built wheel's version after pip read it.
RUN pip install --no-deps -e /opt/src/warp && python -c "import warp, sys; sys.exit(0 if warp.__file__.startswith('/opt/src/warp') else 1)"

# MuJoCo Warp, AMD fork (no deps: they are pinned in requirements-rocm.txt). One patch: sensor.py's `_frame_axis` uses
# `xmat` in its fallback branch without setting it; Warp 1.12 compiled that, Warp 1.16 refuses ("Referencing undefined
# symbol: xmat"). The patch sets the identity there, like the file's other fallback branches (upstream main rewrote it).
COPY docker/rocm/mujoco-warp-warp116-frame-axis.patch /opt/src/
RUN git clone https://github.com/AMD-Ecosystem/mujoco_warp /opt/src/mujoco_warp \
    && git -C /opt/src/mujoco_warp checkout -q ${MJWARP_COMMIT} \
    && git -C /opt/src/mujoco_warp apply /opt/src/mujoco-warp-warp116-frame-axis.patch \
    && pip install --no-deps /opt/src/mujoco_warp

# Everything else at uv.lock's versions, then BAM (vendored) and this project.
COPY docker/rocm/requirements-rocm.txt /tmp/requirements-rocm.txt
RUN pip install --no-deps -r /tmp/requirements-rocm.txt
WORKDIR /work
COPY . /work
RUN pip install --no-deps -e vendor/bam -e . \
    && pip check || true

ENTRYPOINT []
CMD ["python", "-c", "import warp; warp.init()"]
