"""Image loading and preparation for the eye, in numpy + Pillow.

Matches transformers' ``Siglip2ImageProcessorPil`` (checked by the eye
factory to 1e-7): the image keeps its aspect ratio and is resized so that it
fits in at most MAX_PATCHES patches of PATCH x PATCH pixels; values are scaled
to [-1, 1]; the patches are flattened and padded to MAX_PATCHES.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .errors import ImageError
from .params import MAX_IMAGE_PIXELS, MAX_PATCHES, PATCH

type ImageInput = str | Path | Image.Image | NDArray[np.uint8]

# Bump when prepare() changes in any way: the fingerprint memory is keyed on it.
PREP_VERSION = 1


def load_image(src: ImageInput) -> Image.Image:
    """Any supported input -> an RGB Pillow image, checked."""
    try:
        if isinstance(src, Image.Image):
            img = src
        elif isinstance(src, np.ndarray):
            if src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.uint8:
                raise ImageError(
                    f"array images must be H x W x 3 uint8, got {src.shape} {src.dtype}"
                )
            img = Image.fromarray(src, "RGB")
        else:
            path = Path(src)
            if not path.is_file():
                raise ImageError(f"image not found: {path}")
            img = Image.open(path)
        w, h = img.size
        if w < 1 or h < 1:
            raise ImageError(f"empty image ({w} x {h})")
        if w * h > MAX_IMAGE_PIXELS:
            raise ImageError(f"image too large ({w} x {h} > {MAX_IMAGE_PIXELS} pixels)")
        return img.convert("RGB")
    except ImageError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ImageError(
            f"unreadable image {src if not isinstance(src, np.ndarray) else 'array'}: {e}"
        ) from e


def grid_size(
    height: int, width: int, patch: int = PATCH, max_patches: int = MAX_PATCHES, eps: float = 1e-5
) -> tuple[int, int]:
    """Target (height, width) in pixels: the same binary search as transformers'
    ``get_image_size_for_max_num_patches``."""

    def scaled(scale: float, size: int) -> int:
        return int(max(patch, math.ceil(size * scale / patch) * patch))

    lo, hi = eps / 10, 100.0
    while (hi - lo) >= eps:
        mid = (lo + hi) / 2
        if (scaled(mid, height) / patch) * (scaled(mid, width) / patch) <= max_patches:
            lo = mid
        else:
            hi = mid
    return scaled(lo, height), scaled(lo, width)


def prepare(img: Image.Image) -> tuple[NDArray[np.float32], NDArray[np.int64], tuple[int, int]]:
    """RGB image -> (MAX_PATCHES x 3*PATCH*PATCH patches, MAX_PATCHES mask, (rows, cols)).

    Raises ImageError for grids 1 patch wide (an image >= ~128x taller than
    wide): there the eye's position resize is not reproduced exactly.
    """
    th, tw = grid_size(img.height, img.width)
    rows, cols = th // PATCH, tw // PATCH
    if cols < 2 and rows > 1:
        raise ImageError(
            f"image too narrow ({img.width} x {img.height}): it would be 1 patch wide; "
            "images about 128 times taller than wide are not supported"
        )
    a = np.asarray(img.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
    a = a * np.float32(1 / 255)
    a = (a - np.float32(0.5)) / np.float32(0.5)
    p = a.reshape(rows, PATCH, cols, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, -1)
    patches = np.zeros((MAX_PATCHES, p.shape[1]), dtype=np.float32)
    patches[: len(p)] = p
    mask = np.zeros(MAX_PATCHES, dtype=np.int64)
    mask[: len(p)] = 1
    return patches, mask, (rows, cols)
