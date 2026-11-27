"""The fixed parameters of the tool.

These are part of the method, not settings: every number here was chosen or
measured in the lab (see README, "The lab notebook"). Changing one is a new
version of the method (bump PARAMS_VERSION) and needs a new measurement.
"""

from __future__ import annotations

from typing import Final

# 1 (2026-11-25): L2 and T chosen on the validation part, judge learns from train only
# 2 (2026-11-26): L2 and T by cross-validation on train + val, judge learns from train + val
# 3 (2026-11-27): always 5 folds; with groups, whole groups packed into the 5 folds (was: one fold per group)
PARAMS_VERSION: Final = 3

# --- the eye (SigLIP 2 B/16 NaFlex, image half) ---
PATCH: Final = 16  # pixels per patch side
MAX_PATCHES: Final = 256  # NaFlex budget per image
POSITION_GRID: Final = 16  # the learned position map is 16 x 16
EMBED_DIM: Final = 768  # fingerprint length
MAX_IMAGE_PIXELS: Final = 64_000_000  # refuse decompression bombs (~8000 x 8000)

# --- the judge ---
L2_GRID: Final = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1)
T_GRID: Final = (2.0, 1.5, 1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
LBFGS_HISTORY: Final = 10
LBFGS_MAX_ITER: Final = 300
LBFGS_TOL_CHANGE: Final = 1e-9
LBFGS_TOL_GRAD: Final = 1e-7

# --- data ---
# train + val (85 %) are the learning pool; test (15 %) is never learned from
SPLIT: Final = {"train": 0.70, "val": 0.15, "test": 0.15}
CV_FOLDS: Final = 5  # always 5 folds of the pool; with >= 5 groups, whole groups (never split)
SPLIT_SEED: Final = 20261125
MIN_PER_CLASS: Final = 20
WARN_PER_CLASS: Final = 50
PENDING_DAYS: Final = 30

# --- self-improvement ---
RETRAIN_MIN_NEW: Final = 50
RETRAIN_MIN_FRACTION: Final = 0.20
PROMOTE_MAX_CLASS_DROP: Final = 0.10  # 10 points
PROMOTE_MIN_CLASS_TEST: Final = 5  # a class needs this many test examples to be guarded

# --- reports ---
REPORT_THRESHOLDS: Final = (0.5, 0.6, 0.7, 0.8)
CALIBRATION_BINS: Final = 10


def as_dict() -> dict[str, object]:
    """All fixed parameters, for the judge's metadata and the reports."""
    return {k: v for k, v in globals().items() if k.isupper()}
