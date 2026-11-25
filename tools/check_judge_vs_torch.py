"""Gate for the judge: numpy training equals the lab's PyTorch reference.

    <python with torch> tools/check_judge_vs_torch.py <sets.json> <fingerprints.npz> <lab result.json>

Same protocol as the lab: L2 = 1e-3, class-balanced; set "val" answered by
the judge trained on "train"; set "test" by the judge trained on train+val;
answers at T = 0.5. Compares every answer with the lab's, and the final loss
of numpy's L-BFGS with PyTorch's L-BFGS on the same objective. Local data only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_classifier import judge as J


def torch_fit(examples: list[J.Example], k: int, l2: float) -> tuple[np.ndarray, np.ndarray]:
    import torch

    X, y = J.stack(examples)
    xt, yt = torch.from_numpy(X).float(), torch.from_numpy(y)
    w = torch.from_numpy(J.class_weights(y, k)).float()
    torch.manual_seed(0)
    head = torch.nn.Linear(X.shape[1], k)
    opt = torch.optim.LBFGS(head.parameters(), max_iter=300, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = (
            torch.nn.functional.cross_entropy(head(xt), yt, weight=w)
            + l2 * head.weight.pow(2).sum()
        )
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return head.weight.detach().double().numpy(), head.bias.detach().double().numpy()


def main() -> None:
    sets = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    lab = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))["risposte_T0.5"]
    lab_val, lab_test = list(lab)  # the lab stored the "val" answers first, then the "test" ones
    classes = sorted({it["class"] for items in sets.values() for it in items})
    k, l2 = len(classes), 1e-3
    with np.load(sys.argv[2], allow_pickle=False) as z:
        ex = {
            s: [(z[f"{s}/{it['id']}"], classes.index(it["class"])) for it in items]
            for s, items in sets.items()
        }
    ids = {s: [it["id"] for it in items] for s, items in sets.items()}
    diff_total, conf_worst = 0, 0.0
    for target, train_parts, lab_key in (
        ("val", ["train"], lab_val),
        ("test", ["train", "val"], lab_test),
    ):
        tr = [e for p in train_parts for e in ex[p]]
        W, b, info = J.train(tr, k, l2)
        X, y = J.stack(tr)
        sw = J.class_weights(y, k)[y]
        loss_np = J.loss_and_grad(np.concatenate([W.ravel(), b]), X, y, sw, l2, k)[0]
        Wt, bt = torch_fit(tr, k, l2)
        loss_t = J.loss_and_grad(np.concatenate([Wt.ravel(), bt]), X, y, sw, l2, k)[0]
        probs = J.example_probs(W, b, 0.5, ex[target])
        diffs = []
        for i, vid in enumerate(ids[target]):
            mine = classes[int(probs[i].argmax())]
            theirs, conf = lab[lab_key][vid]
            conf_worst = max(conf_worst, abs(float(probs[i].max()) - conf))
            if mine != theirs:
                diffs.append(vid)
        diff_total += len(diffs)
        print(
            f"{target}: {len(ids[target])} answers, {len(diffs)} different {diffs} | loss numpy {loss_np:.8f} "
            f"(iterations {info['iterations']}, stop {info['stop']}) vs torch {loss_t:.8f}"
        )
    print(f"max confidence difference vs lab {conf_worst:.4f}")
    assert diff_total == 0, diff_total


if __name__ == "__main__":
    main()
