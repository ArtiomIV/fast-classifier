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


def test_folds_are_stratified_and_deterministic() -> None:
    labels = [0] * 40 + [1] * 12 + [2] * 6
    ids = [f"e{i:03d}" for i in range(len(labels))]
    folds, how = J.make_folds(ids, labels, [None] * len(ids))
    assert "5 folds" in how and set(folds) == set(range(5))
    for c, n in ((0, 40), (1, 12), (2, 6)):
        per_fold = [
            sum(1 for f, y in zip(folds, labels, strict=True) if y == c and f == k)
            for k in range(5)
        ]
        assert max(per_fold) - min(per_fold) <= 1 and sum(per_fold) == n
    again, _ = J.make_folds(list(reversed(ids)), list(reversed(labels)), [None] * len(ids))
    assert dict(zip(ids, folds, strict=True)) == dict(zip(reversed(ids), again, strict=True))


def test_folds_by_group_when_there_are_enough_groups() -> None:
    groups = [f"evening-{i % 6}" for i in range(60)]
    folds, how = J.make_folds([str(i) for i in range(60)], [i % 3 for i in range(60)], groups)
    assert how == "5 folds of whole groups" and set(folds) == set(range(5))
    for g in set(groups):  # a group is never split between two folds
        assert len({f for gg, f in zip(groups, folds, strict=True) if gg == g}) == 1
    few = [f"evening-{i % 3}" for i in range(60)]  # 3 groups < 5: random folds
    assert (
        "stratified"
        in J.make_folds([str(i) for i in range(60)], [i % 3 for i in range(60)], few)[1]
    )
    one_missing = [*groups[:-1], None]  # a group is needed for every example
    assert "stratified" in J.make_folds([str(i) for i in range(60)], [0] * 60, one_missing)[1]


def test_many_groups_still_make_five_balanced_folds() -> None:
    sizes = [(i * 7) % 5 + 1 for i in range(300)]  # 300 groups of 1..5 examples
    groups = [f"patient-{g:03d}" for g, n in enumerate(sizes) for _ in range(n)]
    ids = [str(i) for i in range(len(groups))]
    folds, how = J.make_folds(ids, [0] * len(ids), groups)
    assert how == "5 folds of whole groups" and set(folds) == set(range(5))
    per_fold = [folds.count(f) for f in range(5)]
    assert max(per_fold) - min(per_fold) <= max(sizes)  # greedy packing: within one group
    for g in set(groups):
        assert len({f for gg, f in zip(groups, folds, strict=True) if gg == g}) == 1
    again, _ = J.make_folds(list(reversed(ids)), [0] * len(ids), list(reversed(groups)))
    assert dict(zip(ids, folds, strict=True)) == dict(zip(reversed(ids), again, strict=True))


def test_the_packing_of_the_readme_example() -> None:
    sizes = {
        "A": 209,
        "B": 187,
        "C": 146,
        "D": 122,
        "E": 94,
        "F": 80,
        "G": 75,
        "H": 73,
        "I": 70,
        "J": 68,
        "K": 44,
    }  # the 11 evenings of the README, by size
    groups = [g for g, n in sizes.items() for _ in range(n)]
    folds, _ = J.make_folds([str(i) for i in range(len(groups))], [0] * len(groups), groups)
    fold_of = dict(zip(groups, folds, strict=True))
    together = sorted(sorted(g for g in sizes if fold_of[g] == f) for f in range(5))
    assert together == [["A"], ["B", "J"], ["C", "H"], ["D", "G", "K"], ["E", "F", "I"]]


def test_fit_cv_chooses_on_out_of_fold_answers() -> None:
    ex = blobs([40, 15, 12], seed=3)
    folds, _ = J.make_folds([str(i) for i in range(len(ex))], [c for _, c in ex], [None] * len(ex))
    scored = [i % 4 != 0 for i in range(len(ex))]  # a quarter "implicit": learned from, not scored
    W, b, T, sel, oof = J.fit_cv(ex, scored, folds, 3)
    assert sel["l2"] in L2_GRID and T in T_GRID and sel["folds"] == 5
    assert oof.shape == (len(ex), 3) and np.allclose(oof.sum(axis=1), 1)
    assert sel["scored"] == sum(scored) and sum(sel["fold_sizes"]) == len(ex)
    W_all, b_all, _ = J.train(ex, 3, sel["l2"])  # the final judge learns from the whole pool
    assert np.abs(W - W_all).max() < 1e-9 and np.abs(b - b_all).max() < 1e-9
    labels = np.array([c for _, c in ex])
    assert J.balanced_accuracy(J.example_probs(W, b, T, ex), labels, 3) > 0.95
