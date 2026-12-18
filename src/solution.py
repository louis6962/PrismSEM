"""InverseSEM — Unified official Challenge 3.23 submission entrypoint (S2 & S3).

Implements both evaluation entrypoints for ZEISS GeminiSEM 500 (EDMORE SmartSEM Remote API):
  - ``solve_s2(session)`` -> ``dict(image=..., focus_wd_mm=..., height_um=...)``
  - ``solve_s3(session, out_path)`` -> writes binary 3D surface mesh (PLY, um, region frame)

Architecture (4-module InverseSEM core, pure IEEE-754 PyTorch/NumPy, zero ground-truth access):
  - ``sem_optics.py``  : Shared electron-optics, 4Q-aBSD photometry, 62 deg horizon & GPU PDE core
  - ``s2_surface.py``  : Track S2 all-in-focus + height-map surface reconstruction
  - ``s3_volume.py``   : Track S3 multi-tilt orthographic photometric-stereo volumetric SDF mesh
  - ``solution.py``    : Official evaluator facade (`mlm3.sem.evaluate` / `evaluate.py`)

Evaluation example:
    python sem_3d_surface/evaluate.py --solution challenges/c3_23_sem_3d_surfaces/src/solution.py \\
        --task S2-a --seeds 3 7 12 --fresh-twin
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from s2_surface import solve_s2 as _solve_s2  # noqa: E402
from s3_volume import solve_s3 as _solve_s3  # noqa: E402


def solve_s2(session: Any) -> dict[str, Any]:
    """Reconstruct an all-in-focus 2048x1536 image, pixel WDs (mm), and height map (um)."""
    return _solve_s2(session)


def solve_s3(session: Any, out_path: str) -> dict[str, Any]:
    """Reconstruct a 3D outer-surface PLY mesh (um, region frame) from a calibrated tilt series."""
    return _solve_s3(session, out_path)


__all__ = ["solve_s2", "solve_s3"]
