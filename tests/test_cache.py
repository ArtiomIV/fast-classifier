from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fast_classifier.cache import FingerprintCache, image_key
from fast_classifier.eye import Eye
from fast_classifier.images import ImageInput

from .conftest import COLORS, FakeEye, colored


class CountingEye(Eye):
    """The real Eye.embed (memory logic) over a fake network that counts its work."""

    def __init__(self, cache: FingerprintCache | None) -> None:  # no model file needed
        self.cache = cache
        self.id = "counting-eye"
        self.computed = 0
        self._fake = FakeEye()

    def _compute(self, images: Sequence[ImageInput]) -> np.ndarray:
        self.computed += len(images)
        return self._fake.embed(images)


def test_keys_follow_content_not_paths(tmp_path: Path) -> None:
    img = colored(COLORS["red"], 1)
    a, b, c = tmp_path / "a.png", tmp_path / "copy.png", tmp_path / "other.png"
    img.save(a)
    img.save(b)
    colored(COLORS["red"], 2).save(c)
    assert image_key(a) == image_key(str(b)) != image_key(c)
    assert image_key(img) == image_key(img.copy()) != image_key(colored(COLORS["red"], 2))
    arr = np.asarray(img)
    assert image_key(arr) == image_key(arr.copy())
    assert image_key(tmp_path / "missing.png") is None


def test_cache_roundtrip(tmp_path: Path) -> None:
    c = FingerprintCache(tmp_path / "fp.sqlite")
    v = np.arange(768, dtype=np.float32)
    c.put_many({"k1": v})
    c.put_many({"k1": v * 2})  # first value wins: a key always means the same image
    got = c.get_many(["k1", "k2"])
    assert set(got) == {"k1"} and np.array_equal(got["k1"], v) and c.count() == 1


def test_embed_computes_each_image_once(tmp_path: Path) -> None:
    eye = CountingEye(FingerprintCache(tmp_path / "fp.sqlite"))
    imgs = [colored(COLORS["blue"], k) for k in range(5)]
    first = eye.embed(imgs[:3])
    assert eye.computed == 3
    again = eye.embed(imgs)  # 3 known + 2 new
    assert eye.computed == 5
    assert np.array_equal(again[:3], first)
    eye.embed(list(reversed(imgs)))
    assert eye.computed == 5  # nothing new


def test_without_memory_everything_is_computed(tmp_path: Path) -> None:
    eye = CountingEye(None)
    imgs = [colored(COLORS["green"], k) for k in range(3)]
    eye.embed(imgs)
    eye.embed(imgs)
    assert eye.computed == 6


def test_real_eye_memory_gives_the_same_fingerprints(real_eye_dir: Path) -> None:
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 256, (400, 300, 3), dtype=np.uint8)) for _ in range(3)]
    plain = Eye.open(real_eye_dir, cache=False).embed(imgs)
    eye = Eye.open(real_eye_dir, threads=2)
    assert eye.cache is not None
    first = eye.embed(imgs)
    second = eye.embed(imgs)
    assert np.abs(first - plain).max() < 1e-5 and np.array_equal(first, second)
    assert eye.cache.count() == 3


def test_memory_is_per_eye(tmp_path: Path) -> None:
    from fast_classifier.cache import default_cache_path

    assert default_cache_path(tmp_path, "a" * 64) != default_cache_path(tmp_path, "b" * 64)


@pytest.mark.parametrize("n", [0])
def test_empty(n: int, tmp_path: Path) -> None:
    eye = CountingEye(FingerprintCache(tmp_path / "fp.sqlite"))
    assert eye.embed([]).shape == (0, 768) and eye.computed == n
