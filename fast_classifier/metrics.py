"""Metrics on a set of examples, the promotion rule, and the text report.

No threshold is applied to the tool's answers. The "if you chose threshold X"
table only tells the app what each threshold WOULD give, so it can pick its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import params as P


def evaluate(
    probs: NDArray[np.float64],
    labels: Sequence[int],
    classes: Sequence[str],
    groups: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """Everything the user needs to judge a judge, on examples it never trained on."""
    y = np.asarray(labels, dtype=np.int64)
    k, n = len(classes), len(y)
    if n == 0:
        return {"n": 0}
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    right = pred == y
    confusion = np.zeros((k, k), dtype=np.int64)
    np.add.at(confusion, (y, pred), 1)
    per_class = {}
    for c, name in enumerate(classes):
        m = y == c
        predicted = pred == c
        per_class[name] = {
            "n": int(m.sum()),
            "recall": float(right[m].mean()) if m.any() else None,
            "precision": float((y[predicted] == c).mean()) if predicted.any() else None,
        }
    recalls = [v["recall"] for v in per_class.values() if v["recall"] is not None]
    thresholds = []
    for t in P.REPORT_THRESHOLDS:
        decided = conf >= t
        thresholds.append(
            {
                "threshold": t,
                "decided": int(decided.sum()),
                "decided_right": int((decided & right).sum()),
                "decided_wrong": int((decided & ~right).sum()),
                "left_to_a_human": int((~decided).sum()),
            }
        )
    out: dict[str, Any] = {
        "n": n,
        "accuracy": float(right.mean()),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "log_loss": float(-np.log(np.clip(probs[np.arange(n), y], 1e-12, None)).mean()),
        "calibration_error": calibration_error(conf, right),
        "per_class": per_class,
        "confusion": {"classes": list(classes), "rows_true_cols_predicted": confusion.tolist()},
        "if_threshold": thresholds,
    }
    if groups is not None and any(g is not None for g in groups):
        by: dict[str, list[bool]] = {}
        for g, r in zip(groups, right, strict=True):
            by.setdefault(g or "(none)", []).append(bool(r))
        out["per_group"] = {
            g: {"n": len(v), "accuracy": float(np.mean(v))} for g, v in sorted(by.items())
        }
    return out


def calibration_error(
    conf: NDArray[np.float64], right: NDArray[np.bool_], bins: int = P.CALIBRATION_BINS
) -> float:
    """Expected calibration error: how far "x % sure" is from "right x % of the time"."""
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(float(conf[m].mean()) - float(right[m].mean()))
    return float(err)


def promotion(old: dict[str, Any], new: dict[str, Any]) -> tuple[bool, str]:
    """The fixed rule: promote only if the mean per-class accuracy is HIGHER and no
    guarded class (>= PROMOTE_MIN_CLASS_TEST test examples) drops more than
    PROMOTE_MAX_CLASS_DROP. A tie keeps the old judge."""
    if new.get("n", 0) == 0:
        return False, "no test examples"
    ob, nb = old["balanced_accuracy"], new["balanced_accuracy"]
    for name, nc in new["per_class"].items():
        oc = old["per_class"].get(name)
        if (
            not oc
            or nc["n"] < P.PROMOTE_MIN_CLASS_TEST
            or nc["recall"] is None
            or oc["recall"] is None
        ):
            continue
        if nc["recall"] < oc["recall"] - P.PROMOTE_MAX_CLASS_DROP - 1e-12:
            return False, (
                f"class {name!r} drops from {oc['recall']:.0%} to {nc['recall']:.0%} "
                f"(more than {P.PROMOTE_MAX_CLASS_DROP:.0%})"
            )
    if nb > ob + 1e-12:
        return True, f"mean per-class accuracy {ob:.1%} -> {nb:.1%}"
    return False, f"not better: mean per-class accuracy {ob:.1%} -> {nb:.1%}"


def format_report(m: dict[str, Any], title: str = "Test report") -> str:
    if not m.get("n"):
        return f"{title}: no test examples."
    lines = [
        title,
        f"  examples: {m['n']}   accuracy: {m['accuracy']:.1%}   mean per-class accuracy: {m['balanced_accuracy']:.1%}",
        f"  log loss: {m['log_loss']:.3f}   calibration error: {m['calibration_error']:.3f}",
        "  per class:",
    ]
    for name, c in m["per_class"].items():
        rec = "-" if c["recall"] is None else f"{c['recall']:.0%}"
        pre = "-" if c["precision"] is None else f"{c['precision']:.0%}"
        lines.append(f"    {name:<24} n={c['n']:<4} right {rec:>5}   precision {pre:>5}")
    classes = m["confusion"]["classes"]
    lines.append("  confusion (rows = true, columns = predicted):")
    lines.append("    " + " " * 24 + " ".join(f"{c[:6]:>6}" for c in classes))
    for name, row in zip(classes, m["confusion"]["rows_true_cols_predicted"], strict=True):
        lines.append(f"    {name:<24}" + " ".join(f"{v:>6}" for v in row))
    lines.append("  if your app used a threshold (the tool itself never does):")
    for t in m["if_threshold"]:
        lines.append(
            f"    {t['threshold']:.0%}: decided {t['decided']:>4} (right {t['decided_right']}, wrong {t['decided_wrong']}), "
            f"left to a human {t['left_to_a_human']}"
        )
    for g, v in m.get("per_group", {}).items():
        lines.append(f"  group {g}: {v['n']} examples, accuracy {v['accuracy']:.1%}")
    return "\n".join(lines)
