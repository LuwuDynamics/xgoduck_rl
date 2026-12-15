"""Fixes from newer mjlab releases, applied to the pinned mjlab 1.3.0.

1. Terrain debug-visualization sites off by default (mjlab #945, 2026-04-27, upstream commit 8cf4664d).
   mjlab 1.3.0's TerrainEntity always adds a visual-only site for every environment origin (plus terrain origins and
   flat patches) to the shared MuJoCo model. With 4,096 environments that is 4,096 extra sites, and MuJoCo Warp computes
   every site's pose in every world at every step: 4,096 x 4,103 site transforms per step (measured on an AMD Radeon AI
   PRO R9700: 1.25 ms per call instead of ~10 us, 5% of GPU time). The sites have no physical effect. Upstream now adds
   them only with `TerrainEntityCfg.debug_vis`; 1.3.0 has no such field, so XGODUCK_TERRAIN_DEBUG_VIS=1 brings them back
   (e.g. for the viewer).
"""

from __future__ import annotations

import os


def apply() -> None:
    try:
        from mjlab.terrains import terrain_entity as _te
    except ImportError:
        return
    cls = _te.TerrainEntity
    if getattr(cls, "_xgoduck_backports", False):
        return
    if "debug_vis" not in getattr(_te.TerrainEntityCfg, "__dataclass_fields__", {}):  # mjlab before #945
        for name in ("_add_env_origin_sites", "_add_terrain_origin_sites", "_add_flat_patch_sites"):
            original = getattr(cls, name)

            def gated(self, _original=original):
                if os.environ.get("XGODUCK_TERRAIN_DEBUG_VIS", "0") == "1":
                    return _original(self)
                return None

            setattr(cls, name, gated)
    cls._xgoduck_backports = True
