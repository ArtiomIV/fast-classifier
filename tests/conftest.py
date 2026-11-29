"""Shared fixtures. Every image here is synthetic: no real frames in this repository."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from fast_classifier.images import ImageInput, load_image
from fast_classifier.params import EMBED_DIM

COLORS = {"red": (220, 40, 40), "green": (40, 200, 60), "blue": (40, 60, 220)}


def colored(
    color: tuple[int, int, int], seed: int, size: tuple[int, int] = (64, 96)
) -> Image.Image:
    """A noisy image of a dominant colour: the 'class' is the colour."""
    rng = np.random.default_rng(seed)
    a = np.empty((size[1], size[0], 3), dtype=np.int64)
    a[:] = color
    a += rng.integers(-60, 60, size=a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


class FakeEye:
    """A deterministic stand-in for the real eye: mean colour -> fixed random projection.

    Same contract as fast_classifier.eye.Eye (``id`` and ``embed``), no model file.
    """

    def __init__(self, eye_id: str = "fake-eye-1") -> None:
        self.id = eye_id
        rng = np.random.default_rng(0)
        self.proj = rng.normal(size=(6, EMBED_DIM))

    def embed(self, images: Sequence[ImageInput]) -> NDArray[np.float32]:
        out = []
        for src in images:
            a = np.asarray(load_image(src), dtype=np.float64) / 255.0
            feat = np.concatenate([a.mean(axis=(0, 1)), a.std(axis=(0, 1))])
            v = (feat - 0.4) @ self.proj
            out.append(v / np.linalg.norm(v))
        return np.asarray(out, dtype=np.float32)


@pytest.fixture
def fake_eye() -> FakeEye:
    return FakeEye()


@pytest.fixture
def real_eye_dir() -> Path:
    """Opt-in tests on the real eye: set FAST_CLASSIFIER_TEST_EYE to an eye folder."""
    d = os.environ.get("FAST_CLASSIFIER_TEST_EYE")
    if not d:
        pytest.skip("set FAST_CLASSIFIER_TEST_EYE to run tests on the real eye")
    return Path(d)


@pytest.fixture(autouse=True)
def _isolated_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests never touch the real user data folder (eye, fingerprint memory) and never
    download the official eye: the tests of the download turn this off themselves."""
    monkeypatch.setenv("FAST_CLASSIFIER_HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.setenv("FAST_CLASSIFIER_OFFLINE", "1")
