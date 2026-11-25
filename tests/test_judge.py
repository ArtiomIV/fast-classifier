from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fast_classifier import judge as J
from fast_classifier.params import L2_GRID, T_GRID


def blobs(n_per: list[int], d: int = 12, seed: int = 0, spread: float = 0.6) -> list[J.Example]:
    """Synthetic examples: one Gaussian blob per class, 3 'images' per example."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(len(n_per), d)) * 2
    out = []
    for c, n in enumerate(n_per):
        for _ in range(n):
            base = centres[c] + rng.normal(size=d) * spread
            out.append(((base + rng.normal(size=(3, d)) * 0.1).astype(np.float32), c))
    return out


def test_class_weights_balance_classes() -> None:
    y = np.array([0] * 152 + [1] * 25 + [2] * 17, dtype=np.int64)
    w = J.class_weights(y, 4)
    totals = [w[c] * (y == c).sum() for c in range(3)]
    assert np.allclose(totals, totals[0])
    assert w[3] == 0.0  # absent class


def test_gradient_matches_finite_differences() -> None:
    ex = blobs([6, 4, 3], d=5)
    X, y = J.stack(ex)
    sw = J.class_weights(y, 3)[y]
    rng = np.random.default_rng(1)
    theta = rng.normal(size=3 * 5 + 3) * 0.3
    _, g = J.loss_and_grad(theta, X, y, sw, 1e-2, 3)
    eps = 1e-6
    num = np.array(
        [
            (
                J.loss_and_grad(theta + eps * e, X, y, sw, 1e-2, 3)[0]
                - J.loss_and_grad(theta - eps * e, X, y, sw, 1e-2, 3)[0]
            )
            / (2 * eps)
            for e in np.eye(len(theta))
        ]
    )
    assert np.abs(num - g).max() < 1e-6


def test_lbfgs_on_a_quadratic() -> None:
    A = np.diag([1.0, 10.0, 100.0])
    target = np.array([1.0, -2.0, 3.0])
    x, info = J.lbfgs(
        lambda x: (float(0.5 * (x - target) @ A @ (x - target)), A @ (x - target)), np.zeros(3)
    )
    assert np.abs(x - target).max() < 1e-5
    assert info["stop"] in {"gradient", "loss_change", "step"}


def test_training_is_deterministic_and_accurate() -> None:
    ex = blobs([40, 15, 10])
    W1, b1, info = J.train(ex, 3, 1e-3)
    W2, b2, _ = J.train(list(reversed(ex)), 3, 1e-3)
    assert np.abs(W1 - W2).max() < 1e-6 and np.abs(b1 - b2).max() < 1e-6
    probs = J.example_probs(W1, b1, 1.0, ex)
    labels = np.array([c for _, c in ex])
    assert J.balanced_accuracy(probs, labels, 3) > 0.95
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert info["iterations"] <= 300


def test_l2_brakes_the_weights() -> None:
    ex = blobs([20, 20])
    small = np.abs(J.train(ex, 2, 1e-1)[0]).sum()
    large = np.abs(J.train(ex, 2, 1e-4)[0]).sum()
    assert small < large


def test_temperature_changes_confidence_not_the_winner() -> None:
    ex = blobs([20, 20, 20])
    W, b, _ = J.train(ex, 3, 1e-3)
    j = J.Judge(["a", "b", "c"], W, b, 1.0, "eye")
    e = ex[0][0][:1]  # one image
    p1 = j.image_probs(e)
    j.T = 0.5
    p2 = j.image_probs(e)
    assert p1.argmax() == p2.argmax() and p2.max() > p1.max()


def test_fit_chooses_from_the_fixed_grids() -> None:
    tr, va = blobs([30, 12, 10], seed=1), blobs([8, 4, 4], seed=2)
    _, _, T, sel = J.fit(tr, va, 3)
    assert sel["l2"] in L2_GRID and T in T_GRID
    assert len(sel["l2_tried"]) == len(L2_GRID) and set(sel["T_tried"]) == set(T_GRID)


def test_judge_save_load_roundtrip(tmp_path: Path) -> None:
    ex = blobs([10, 10])
    W, b, _ = J.train(ex, 2, 1e-3)
    j = J.Judge(["cats", "dogs"], W, b, 0.5, "eye-123", {"version": "v001", "note": "x"})
    j.save(tmp_path)
    k = J.Judge.load(tmp_path, "v001")
    assert k.classes == ["cats", "dogs"] and k.eye_id == "eye-123" and k.T == 0.5
    assert np.array_equal(k.W, j.W) and k.meta["note"] == "x"
    assert np.allclose(k.probs(ex[0][0]), j.probs(ex[0][0]))


def test_judge_load_refuses_pickles(tmp_path: Path) -> None:
    np.save(tmp_path / "x.npy", np.array([object()], dtype=object), allow_pickle=True)
    (tmp_path / "v009.json").write_text(
        '{"classes": ["a"], "eye_id": "e", "T": 1}', encoding="utf-8"
    )
    np.savez(
        tmp_path / "v009.npz", W=np.array([object()], dtype=object), b=np.zeros(1), T=np.array(1.0)
    )
    with pytest.raises(Exception, match="cannot read judge"):
        J.Judge.load(tmp_path, "v009")
