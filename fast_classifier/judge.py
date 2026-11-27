"""The judge: one linear layer + softmax on the fingerprints, trained in numpy.

Loss (identical to the lab's PyTorch reference):

    sum_i w[y_i] * nll_i / sum_i w[y_i]  +  l2 * sum(W ** 2)

with w[c] = N / (K * N_c) computed on the training images (class balancing),
no penalty on the biases. Each image is one sample carrying its example's
label. Optimised with full-batch L-BFGS from zero (the problem is convex:
same data, same judge). An example's probabilities are the mean of its
images' softmax(logits / T).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import params as P
from .errors import TaskError

F64 = NDArray[np.float64]
Example = tuple[NDArray[np.float32], int]  # (n_images x D fingerprints, class index)


# ---------------------------------------------------------------- maths
def softmax(z: F64) -> F64:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=-1, keepdims=True), dtype=np.float64)


def class_weights(y: NDArray[np.int64], k: int) -> F64:
    """w[c] = N / (K * N_c); 0 for a class with no samples."""
    counts = np.bincount(y, minlength=k).astype(np.float64)
    w = np.zeros(k)
    present = counts > 0
    w[present] = counts.sum() / (k * counts[present])
    return w


def loss_and_grad(
    theta: F64, X: F64, y: NDArray[np.int64], sw: F64, l2: float, k: int
) -> tuple[float, F64]:
    d = X.shape[1]
    W = theta[: k * d].reshape(k, d)
    b = theta[k * d :]
    p = softmax(X @ W.T + b)
    total = sw.sum()
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-300, None))
    loss = float((sw * nll).sum() / total + l2 * (W * W).sum())
    g = p
    g[np.arange(len(y)), y] -= 1.0
    g *= (sw / total)[:, None]
    gW = g.T @ X + 2.0 * l2 * W
    gb = g.sum(axis=0)
    return loss, np.concatenate([gW.ravel(), gb])


def lbfgs(
    fun: Callable[[F64], tuple[float, F64]],
    x0: F64,
    history: int = P.LBFGS_HISTORY,
    max_iter: int = P.LBFGS_MAX_ITER,
    tol_change: float = P.LBFGS_TOL_CHANGE,
    tol_grad: float = P.LBFGS_TOL_GRAD,
) -> tuple[F64, dict[str, Any]]:
    """Minimise a smooth function: L-BFGS two-loop recursion + Armijo backtracking.

    Stops when the gradient (max abs) <= tol_grad, or the loss or the step
    changes by less than tol_change, or after max_iter iterations.
    """
    x = x0.copy()
    f, g = fun(x)
    evals, it = 1, 0
    s_hist: list[F64] = []
    y_hist: list[F64] = []
    reason = "max_iter"
    if np.abs(g).max() <= tol_grad:
        return x, {"iterations": 0, "evaluations": evals, "loss": f, "stop": "gradient"}
    for it in range(1, max_iter + 1):  # noqa: B007 - `it` is reported after the loop
        q = g.copy()
        alphas = []
        for s, yv in zip(reversed(s_hist), reversed(y_hist), strict=True):
            a = (s @ q) / (yv @ s)
            q -= a * yv
            alphas.append(a)
        if s_hist:
            q *= (s_hist[-1] @ y_hist[-1]) / (y_hist[-1] @ y_hist[-1])
        for (s, yv), a in zip(zip(s_hist, y_hist, strict=True), reversed(alphas), strict=True):
            bcoef = (yv @ q) / (yv @ s)
            q += s * (a - bcoef)
        d = -q
        gtd = float(g @ d)
        if gtd > -1e-15:  # not a descent direction: restart from steepest descent
            s_hist.clear()
            y_hist.clear()
            d = -g
            gtd = float(g @ d)
        t = 1.0 if s_hist else min(1.0, 1.0 / float(np.abs(g).sum()))
        while True:
            x_new = x + t * d
            f_new, g_new = fun(x_new)
            evals += 1
            if f_new <= f + 1e-4 * t * gtd or t < 1e-20:
                break
            t *= 0.5
        s = x_new - x
        yv = g_new - g
        if s @ yv > 1e-10:  # keep the curvature pair only when it is positive
            s_hist.append(s)
            y_hist.append(yv)
            if len(s_hist) > history:
                s_hist.pop(0)
                y_hist.pop(0)
        change = abs(f_new - f)
        x, f, g = x_new, f_new, g_new
        if np.abs(g).max() <= tol_grad:
            reason = "gradient"
            break
        if change < tol_change:
            reason = "loss_change"
            break
        if np.abs(s).max() <= tol_change:
            reason = "step"
            break
    return x, {"iterations": it, "evaluations": evals, "loss": f, "stop": reason}


def stack(examples: Sequence[Example]) -> tuple[F64, NDArray[np.int64]]:
    X = np.concatenate([e for e, _ in examples]).astype(np.float64)
    y = np.concatenate([np.full(len(e), c, dtype=np.int64) for e, c in examples])
    return X, y


def train(examples: Sequence[Example], k: int, l2: float) -> tuple[F64, F64, dict[str, Any]]:
    """Fit W (k x D) and b (k) on the examples' images. Deterministic."""
    X, y = stack(examples)
    sw = class_weights(y, k)[y]
    d = X.shape[1]
    theta, info = lbfgs(lambda t: loss_and_grad(t, X, y, sw, l2, k), np.zeros(k * d + k))
    return theta[: k * d].reshape(k, d), theta[k * d :], info


def example_probs(W: F64, b: F64, T: float, examples: Sequence[Example]) -> F64:
    """(n_examples x K): mean over each example's images of softmax(logits / T)."""
    return np.stack(
        [softmax((e.astype(np.float64) @ W.T + b) / T).mean(axis=0) for e, _ in examples]
    )


def balanced_accuracy(probs: F64, labels: NDArray[np.int64], k: int) -> float:
    pred = probs.argmax(axis=1)
    recalls = [float((pred[labels == c] == c).mean()) for c in range(k) if (labels == c).any()]
    return float(np.mean(recalls)) if recalls else 0.0


def log_loss(probs: F64, labels: NDArray[np.int64]) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())


# ---------------------------------------------------------------- the judge object
@dataclass
class Judge:
    classes: list[str]
    W: F64
    b: F64
    T: float
    eye_id: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def version(self) -> str:
        return str(self.meta.get("version", "?"))

    def image_probs(self, fingerprints: NDArray[np.float32]) -> F64:
        return softmax((fingerprints.astype(np.float64) @ self.W.T + self.b) / self.T)

    def probs(self, fingerprints: NDArray[np.float32]) -> F64:
        """One example's probabilities (mean over its images)."""
        if len(fingerprints) == 0:
            raise TaskError("no images to classify")
        return self.image_probs(fingerprints).mean(axis=0)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        v = self.version
        np.savez(folder / f"{v}.npz", W=self.W, b=self.b, T=np.array(self.T))
        meta = {**self.meta, "classes": self.classes, "eye_id": self.eye_id, "T": self.T}
        (folder / f"{v}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, folder: Path, version: str) -> Judge:
        try:
            meta = json.loads((folder / f"{version}.json").read_text(encoding="utf-8"))
            with np.load(folder / f"{version}.npz", allow_pickle=False) as z:
                W, b, T = z["W"].astype(np.float64), z["b"].astype(np.float64), float(z["T"])
        except (OSError, KeyError, ValueError) as e:
            raise TaskError(f"cannot read judge {version} in {folder}: {e}") from e
        classes = list(meta.pop("classes"))
        eye_id = str(meta.pop("eye_id"))
        meta.pop("T", None)
        if W.shape != (len(classes), W.shape[1]) or b.shape != (len(classes),):
            raise TaskError(f"judge {version} is malformed")
        return cls(classes, W, b, T, eye_id, meta)


def fit(
    train_set: Sequence[Example], val_set: Sequence[Example], k: int
) -> tuple[F64, F64, float, dict[str, Any]]:
    """Train on training, choose L2 then T on validation (the fixed procedure).

    L2: best mean per-class accuracy on validation (T = 1), then lower loss.
    T:  lowest validation loss of the example probabilities.
    Returns W, b, T and the selection record.
    """
    if not train_set or not val_set:
        raise TaskError("training and validation parts must not be empty")
    labels = np.array([c for _, c in val_set], dtype=np.int64)
    best: tuple[float, float, float, F64, F64, dict[str, Any]] | None = None
    tried = []
    for l2 in P.L2_GRID:
        W, b, info = train(train_set, k, l2)
        pr = example_probs(W, b, 1.0, val_set)
        bacc, ll = balanced_accuracy(pr, labels, k), log_loss(pr, labels)
        tried.append({"l2": l2, "val_balanced_accuracy": bacc, "val_loss": ll, **info})
        if best is None or (bacc, -ll) > (best[0], -best[1]):
            best = (bacc, ll, l2, W, b, info)
    assert best is not None
    _, _, l2, W, b, _ = best
    t_losses = {t: log_loss(example_probs(W, b, t, val_set), labels) for t in P.T_GRID}
    T = min(t_losses, key=lambda t: t_losses[t])
    return W, b, T, {"l2": l2, "T": T, "l2_tried": tried, "T_tried": t_losses}


def make_folds(
    ids: Sequence[str], labels: Sequence[int], groups: Sequence[str | None], k: int = P.CV_FOLDS
) -> tuple[list[int], str]:
    """Assign every example of the learning pool to one of ``k`` cross-validation folds.

    With a group for every example and at least ``k`` groups: whole groups are
    packed into the folds, largest group first, each into the fold that is the
    smallest at that moment. A group is never split, so the judge is always
    tested on groups it never saw; the folds come out about the same size,
    whatever the number of groups. Otherwise: ``k`` folds stratified by class.
    Deterministic in both cases (ties broken by name / sorted ids, fixed seed).
    """
    if all(g is not None for g in groups) and len({*groups}) >= k:
        size: dict[str, int] = {}
        for g in groups:
            size[str(g)] = size.get(str(g), 0) + 1
        fold_of: dict[str, int] = {}
        load = [0] * k
        for g in sorted(size, key=lambda name: (-size[name], name)):
            f = min(range(k), key=lambda i: (load[i], i))
            fold_of[g] = f
            load[f] += size[g]
        return [fold_of[str(g)] for g in groups], f"{k} folds of whole groups"
    folds = [0] * len(ids)
    by_class: dict[int, list[int]] = {}
    for i, c in enumerate(labels):
        by_class.setdefault(int(c), []).append(i)
    rng = random.Random(P.SPLIT_SEED)  # noqa: S311 - a repeatable shuffle, not security
    offset = 0
    for c in sorted(by_class):
        idx = sorted(by_class[c], key=lambda i: ids[i])
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[i] = (offset + j) % k
        offset += len(idx)  # keep rotating, so small classes spread over the folds
    return folds, f"{k} folds, stratified by class"


def fit_cv(
    examples: Sequence[Example], scored: Sequence[bool], folds: Sequence[int], k: int
) -> tuple[F64, F64, float, dict[str, Any], F64]:
    """Choose L2 and T by cross-validation, then train the final judge on everything.

    For every L2 of the grid, each fold is answered by a judge trained on the
    other folds: every example gets an out-of-fold answer. L2 = best mean
    per-class accuracy of those answers (T = 1), then lower loss; T = lowest
    loss of the same answers. Only ``scored`` examples (labelled by a person)
    count for the choice; all examples are learned from.

    Also returns the out-of-fold answers (example x class probabilities) at the
    chosen L2 and T: for every example, the answer of a judge that never saw it.
    """
    n_folds = max(folds) + 1
    if n_folds < 2:
        raise TaskError("cross-validation needs at least 2 folds")
    labels = np.array([c for _, c in examples], dtype=np.int64)
    mask = np.asarray(scored, dtype=bool)
    if not mask.any():
        raise TaskError("no example labelled by a person to choose the knobs on")
    fold_arr = np.asarray(folds)
    tried = []
    best: tuple[float, float, float, list[F64]] | None = None
    for l2 in P.L2_GRID:
        logits: list[F64] = [np.zeros(0)] * len(examples)
        for f in range(n_folds):
            train_part = [ex for ex, ff in zip(examples, folds, strict=True) if ff != f]
            W, b, _ = train(train_part, k, l2)
            for i in np.flatnonzero(fold_arr == f).tolist():
                logits[i] = examples[i][0].astype(np.float64) @ W.T + b
        probs = np.stack([softmax(z).mean(axis=0) for z in logits])
        bacc = balanced_accuracy(probs[mask], labels[mask], k)
        ll = log_loss(probs[mask], labels[mask])
        tried.append({"l2": l2, "cv_balanced_accuracy": bacc, "cv_loss": ll})
        if best is None or (bacc, -ll) > (best[0], -best[1]):
            best = (bacc, ll, l2, logits)
    assert best is not None
    _, _, l2, logits = best
    t_losses = {}
    for t in P.T_GRID:
        probs = np.stack([softmax(z / t).mean(axis=0) for z in logits])
        t_losses[t] = log_loss(probs[mask], labels[mask])
    T = min(t_losses, key=lambda t: t_losses[t])
    oof = np.stack([softmax(z / T).mean(axis=0) for z in logits])
    W, b, info = train(examples, k, l2)
    selection = {
        "method": "cross-validation",
        "folds": n_folds,
        "fold_sizes": [int((fold_arr == f).sum()) for f in range(n_folds)],
        "scored": int(mask.sum()),
        "l2": l2,
        "T": T,
        "l2_tried": tried,
        "T_tried": t_losses,
        "final_training": info,
    }
    return W, b, T, selection, oof
