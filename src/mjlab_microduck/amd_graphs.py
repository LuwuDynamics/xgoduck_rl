"""Let mjlab capture GPU graphs on AMD GPUs (ROCm).

mjlab 1.3.0 (`Simulation._should_use_cuda_graph`) captures the physics step, forward, reset and sensing into Warp
graphs only when Warp reports a CUDA driver version of 12.4 or newer. AMD's HIP build of Warp
(github.com/AMD-Ecosystem/warp) reports no CUDA driver version (`driver_version` is None, `hip_version` is set), so
mjlab prints "CUDA Graphs disabled: driver version unavailable" and launches every kernel one by one: correct, but slower.

HIP supports graph capture and replay (Warp's `ScopedCapture` / `capture_launch` work on AMD GPUs; only conditional
graph nodes do not, and mjlab does not use them). So on a HIP device with Warp's memory pool on, use graphs as mjlab
does on CUDA. CUDA and CPU runs are not touched.

The HIP build is Warp 1.16, which moved `wp.context` to `warp._src.context`; mjlab 1.3.0's check reads
`wp.context.runtime` and would raise AttributeError there. So on a HIP device this replacement always decides, also
when graphs are turned off.

Off by default (tested 2026-12-14, AMD-Ecosystem/mujoco_warp 3.8.1+amd0): mjlab's capture of the physics step fails
with "Cannot synchronize stream while graph capture is active", because the fork runs collision on a second stream and
syncs it mid-step, and its solver reads convergence back to the host every 3 iterations. XGODUCK_HIP_GRAPHS=1 tries
mjlab's capture anyway (for testing fixes); without it, AMD runs launch kernels one by one, which works.
"""

from __future__ import annotations

import os


def _hip_runtime() -> tuple[int, int] | None:
    import warp as wp

    try:
        context = wp.context  # Warp <= 1.12 (the CUDA install)
    except AttributeError:
        from warp._src import context  # Warp 1.16 (the AMD build)
    return getattr(context.runtime, "hip_version", None) if context.runtime else None


def apply() -> None:
    try:
        from mjlab.sim import sim as _sim
    except ImportError:
        return
    original = _sim.Simulation._should_use_cuda_graph
    if getattr(original, "_xgoduck_hip", False):
        return

    def _should_use_cuda_graph(self) -> bool:
        import warp as wp

        if self.wp_device.is_cuda and _hip_runtime() is not None:
            if os.environ.get("XGODUCK_HIP_GRAPHS", "0") != "1":
                print("[INFO] GPU graphs off on the AMD GPU (XGODUCK_HIP_GRAPHS=1 to try them)")
                return False
            if wp.is_mempool_enabled(self.wp_device):
                print(f"[INFO] GPU graphs on (AMD GPU, HIP {'.'.join(map(str, _hip_runtime()))})")
                return True
            print("[WARNING] GPU graphs disabled on the AMD GPU: Warp memory pool disabled")
            return False
        return original(self)

    _should_use_cuda_graph._xgoduck_hip = True
    _sim.Simulation._should_use_cuda_graph = _should_use_cuda_graph
