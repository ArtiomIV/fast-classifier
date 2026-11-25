from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fast_classifier.errors import ImageError
from fast_classifier.images import grid_size, load_image, prepare
from fast_classifier.params import MAX_PATCHES, PATCH


@pytest.mark.parametrize(
    ("w", "h", "rows", "cols"),
    [
        (640, 1138, 21, 12),  # vertical 9:16 phone frame
        (1138, 640, 12, 21),  # horizontal 16:9
        (640, 427, 13, 19),  # 3:2 photo
        (500, 500, 16, 16),
        (16, 16, 16, 16),  # tiny images are scaled UP to the budget
    ],
)
def test_grid_follows_the_shape(w: int, h: int, rows: int, cols: int) -> None:
    th, tw = grid_size(h, w)
    assert (th // PATCH, tw // PATCH) == (rows, cols)
    assert rows * cols <= MAX_PATCHES


def test_prepare_shapes_mask_and_range() -> None:
    img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (1138, 640, 3), dtype=np.uint8))
    patches, mask, (rows, cols) = prepare(img)
    assert patches.shape == (MAX_PATCHES, PATCH * PATCH * 3) and patches.dtype == np.float32
    assert mask.sum() == rows * cols == 252
    assert patches.min() >= -1.0 and patches.max() <= 1.0
    assert not patches[rows * cols :].any()  # padding is zeros


def test_patch_order_is_row_major_and_channels_last() -> None:
    # 2 x 2 grid of flat colours -> patches come out top-left, top-right, bottom-left, bottom-right
    a = np.zeros((32, 32, 3), dtype=np.uint8)
    a[:16, :16] = (255, 0, 0)
    a[:16, 16:] = (0, 255, 0)
    a[16:, :16] = (0, 0, 255)
    a[16:, 16:] = (255, 255, 255)
    img = Image.fromarray(a).resize((16 * 16, 16 * 16), Image.Resampling.NEAREST)  # 16 x 16 grid
    patches, _, (rows, cols) = prepare(img)
    assert (rows, cols) == (16, 16)
    first = patches[0].reshape(PATCH, PATCH, 3)
    assert np.allclose(first[..., 0], 1.0) and np.allclose(first[..., 1], -1.0)
    last_of_first_row = patches[cols - 1].reshape(PATCH, PATCH, 3)
    assert np.allclose(last_of_first_row[..., 1], 1.0) and np.allclose(
        last_of_first_row[..., 0], -1.0
    )


def test_too_narrow_is_refused() -> None:
    with pytest.raises(ImageError, match="too narrow"):
        prepare(Image.new("RGB", (10, 2000)))
    prepare(Image.new("RGB", (2000, 10)))  # very wide is fine: grids 1 patch TALL are exact


def test_load_image_inputs(tmp_path: Path) -> None:
    a = np.full((20, 30, 3), 7, dtype=np.uint8)
    p = tmp_path / "x.png"
    Image.fromarray(a).save(p)
    for src in (p, str(p), Image.open(p), a):
        img = load_image(src)
        assert img.mode == "RGB" and img.size == (30, 20)
    grey = tmp_path / "g.png"
    Image.new("L", (5, 5)).save(grey)
    assert load_image(grey).mode == "RGB"


@pytest.mark.parametrize(
    "bad", ["missing.jpg", np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4, 3))]
)
def test_load_image_refuses(tmp_path: Path, bad: object) -> None:
    src = tmp_path / bad if isinstance(bad, str) else bad
    with pytest.raises(ImageError):
        load_image(src)  # type: ignore[arg-type]


def test_load_image_refuses_garbage(tmp_path: Path) -> None:
    p = tmp_path / "fake.jpg"
    p.write_bytes(b"not an image")
    with pytest.raises(ImageError, match="unreadable"):
        load_image(p)
