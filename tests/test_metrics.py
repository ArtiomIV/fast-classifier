from __future__ import annotations

import numpy as np

from fast_classifier.metrics import (
    calibration_error,
    evaluate,
    format_mistakes,
    format_report,
    mistakes,
    promotion,
)

CLS = ["a", "b", "c"]


def onehot(pred: list[int], conf: float = 0.9) -> np.ndarray:
    p = np.full((len(pred), 3), (1 - conf) / 2)
    p[np.arange(len(pred)), pred] = conf
    return p


def test_evaluate_counts_and_confusion() -> None:
    labels = [0, 0, 1, 1, 2, 2]
    pred = [0, 1, 1, 1, 2, 0]
    m = evaluate(onehot(pred), labels, CLS, ["g1", "g1", "g1", "g2", "g2", "g2"])
    assert m["n"] == 6 and abs(m["accuracy"] - 4 / 6) < 1e-9
    assert abs(m["balanced_accuracy"] - (0.5 + 1 + 0.5) / 3) < 1e-9
    assert m["confusion"]["rows_true_cols_predicted"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m["per_class"]["b"]["precision"] == 2 / 3
    assert m["per_group"]["g1"]["n"] == 3
    g2_60 = next(t for t in m["per_group"]["g2"]["if_threshold"] if t["threshold"] == 0.6)
    assert (g2_60["decided"], g2_60["decided_wrong"]) == (3, 1)
    assert "per group" in format_report(m)
    t60 = next(t for t in m["if_threshold"] if t["threshold"] == 0.6)
    assert (t60["decided"], t60["decided_right"], t60["decided_wrong"]) == (6, 4, 2)
    assert "confusion" in format_report(m)


def test_threshold_table_leaves_unsure_to_a_human() -> None:
    m = evaluate(onehot([0, 1], conf=0.55), [0, 1], CLS)
    t60 = next(t for t in m["if_threshold"] if t["threshold"] == 0.6)
    assert t60["decided"] == 0 and t60["left_to_a_human"] == 2


def test_calibration_error() -> None:
    assert calibration_error(np.array([1.0, 1.0]), np.array([True, True])) == 0.0
    assert abs(calibration_error(np.array([0.9, 0.9]), np.array([False, False])) - 0.9) < 1e-9


def test_absent_class_has_no_recall() -> None:
    m = evaluate(onehot([0, 0]), [0, 0], CLS)
    assert m["per_class"]["c"]["recall"] is None and m["balanced_accuracy"] == 1.0


def _m(bacc: float, recalls: dict[str, tuple[int, float]]) -> dict:
    return {
        "n": 50,
        "balanced_accuracy": bacc,
        "per_class": {k: {"n": n, "recall": r, "precision": None} for k, (n, r) in recalls.items()},
    }


def test_promotion_rule() -> None:
    old = _m(0.80, {"a": (30, 0.9), "b": (10, 0.7), "c": (3, 0.8)})
    assert promotion(old, _m(0.85, {"a": (30, 0.92), "b": (10, 0.75), "c": (3, 0.85)}))[0]
    assert not promotion(old, _m(0.80, {"a": (30, 0.9), "b": (10, 0.7), "c": (3, 0.8)}))[
        0
    ]  # tie keeps old
    ok, why = promotion(old, _m(0.86, {"a": (30, 0.99), "b": (10, 0.55), "c": (3, 0.9)}))
    assert not ok and "'b'" in why  # a guarded class lost 15 points
    assert promotion(old, _m(0.85, {"a": (30, 0.95), "b": (10, 0.7), "c": (3, 0.33)}))[
        0
    ]  # c has < 5: unguarded
    assert not promotion(old, {"n": 0})[0]


def test_mistakes_most_confident_first() -> None:
    probs = np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1], [0.05, 0.05, 0.9], [0.6, 0.3, 0.1]])
    labels = [0, 0, 1, 1]  # rows 1 (0.7 b, label a) and 2 (0.9 c, label b) are wrong; 3 too
    out = mistakes(probs, labels, CLS, ["e0", "e1", "e2", "e3"], ["g", "g", "h", None])
    assert [m["id"] for m in out] == ["e2", "e1", "e3"]
    assert out[0] == {
        "id": "e2",
        "group": "h",
        "label": "b",
        "answer": "c",
        "confidence": 0.9,
        "label_probability": 0.05,
    }
    text = format_mistakes(out, limit=2)
    assert "e2" in text and "1 more" in text
    assert format_mistakes([], 5) == "Out-of-fold mistakes: none."
