"""Gate for the eye: the package's fingerprints equal the lab's reference ones.

    uv run python tools/check_eye_vs_lab.py <eye dir> <sets.json> <reference.npz>

sets.json: {"<set>": [{"id": ..., "frames": [paths]}...]}; reference.npz holds
"<set>/<id>" -> (n, 768) fingerprints made by the lab code. Local data only:
nothing of it lives in this repository. Fails if torch gets imported.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_classifier.eye import Eye


def main() -> None:
    eye_dir, sets_path, ref_path = (Path(a) for a in sys.argv[1:4])
    sets = json.loads(sets_path.read_text(encoding="utf-8"))
    eye = Eye.open(eye_dir)
    worst, n, times = 0.0, 0, []
    with np.load(ref_path, allow_pickle=False) as ref:
        for name, items in sets.items():
            for it in items:
                t = time.perf_counter()
                e = eye.embed(it["frames"])
                times.append(time.perf_counter() - t)
                worst = max(worst, float(np.abs(e - ref[f"{name}/{it['id']}"]).max()))
                n += 1
    print(
        f"{n} examples, max fingerprint difference vs lab {worst:.2e}, "
        f"median {statistics.median(times):.3f} s per example, torch loaded: {'torch' in sys.modules}"
    )
    assert "torch" not in sys.modules
    assert worst <= 1e-4, worst


if __name__ == "__main__":
    main()
