"""NaFlex patch positions, resized outside the network.

The eye learned a POSITION_GRID x POSITION_GRID map of positions. For an image
cut into rows x cols patches, NaFlex resizes that map (antialiased bilinear) to
rows x cols. The resize is linear and separable, so it is
``A[rows] @ P @ A[cols].T`` with small interpolation matrices ``A[n]``
(n x 16) computed once by the eye factory with PyTorch itself and shipped with
the eye. Exact (<= 1e-6) on every grid at least 2 patches wide.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .errors import EyeError
from .params import MAX_PATCHES


class Positions:
    def __init__(self, table: NDArray[np.float32], mats: dict[int, NDArray[np.float32]]) -> None:
        if table.ndim != 3 or table.shape[0] != table.shape[1]:
            raise EyeError(f"bad position table shape {table.shape}")
        self.table = table
        self.mats = mats

    @classmethod
    def load(cls, path: Path) -> Positions:
        try:
            with np.load(path, allow_pickle=False) as z:
                table = z["table"].astype(np.float32)
                mats = {int(k[1:]): z[k].astype(np.float32) for k in z.files if k.startswith("A")}
        except (OSError, KeyError, ValueError) as e:
            raise EyeError(f"cannot read the position file {path}: {e}") from e
        missing = [n for n in range(1, MAX_PATCHES + 1) if n not in mats]
        if missing:
            raise EyeError(f"position file {path} lacks sizes {missing[:5]}...")
        return cls(table, mats)

    def resized(self, rows: int, cols: int) -> NDArray[np.float32]:
        """The position map for a rows x cols grid, flattened and padded to MAX_PATCHES.

        Padding rows repeat the first position, as NaFlex does (they are masked anyway).
        """
        r = np.einsum("hi,ijc,wj->hwc", self.mats[rows], self.table, self.mats[cols], optimize=True)
        r = r.reshape(rows * cols, -1)
        out = np.empty((MAX_PATCHES, r.shape[1]), dtype=np.float32)
        out[: rows * cols] = r
        out[rows * cols :] = r[0]
        return out
