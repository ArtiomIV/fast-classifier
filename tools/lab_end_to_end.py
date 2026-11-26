"""A.12 — the whole tool on real data, used exactly as a client would.

    uv run python tools/lab_end_to_end.py <eye dir> <sets.json> <task dir> --initial A B --later C

sets.json: {"<set>": [{"id": ..., "class": ..., "frames": [image paths]}...]}.
1. setup: a CSV of the initial sets (group = set name) -> new task -> add -> train -> report
2. use: every example of the later sets is classified (as on arrival) and then
   confirmed with its true class (as an operator would: same class = explicit
   confirmation, different = correction)
3. improve: ready()? then improve() -> promoted or discarded, with the reason
Local data only (the task folder must be outside the repository).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_classifier import Eye, Task
from fast_classifier.metrics import format_report


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("eye", type=Path)
    ap.add_argument("sets", type=Path)
    ap.add_argument("task", type=Path)
    ap.add_argument("--initial", nargs="+", required=True)
    ap.add_argument("--later", nargs="*", default=[])
    ap.add_argument(
        "--also-initial-class",
        nargs="*",
        default=[],
        help="examples of these classes in the later sets join the initial dataset",
    )
    ap.add_argument("--names", nargs="*", default=[], help="display names for the sets, same order")
    ap.add_argument("--threads", type=int, help="CPU threads for the eye (default: all)")
    args = ap.parse_args()
    sets = json.loads(args.sets.read_text(encoding="utf-8"))
    keys = list(sets)
    names = dict(zip(keys, args.names or keys, strict=False))
    classes = sorted({it["class"] for items in sets.values() for it in items})
    n_images = max(len(it["frames"]) for items in sets.values() for it in items)
    args.task.parent.mkdir(parents=True, exist_ok=True)

    # 1. setup
    t0 = time.perf_counter()
    eye = Eye.open(args.eye, threads=args.threads)
    csv_path = args.task.with_suffix(".initial.csv")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "class", "images", "group"])
        initial = [(s, it) for s in args.initial for it in sets[s]]
        initial += [
            (s, it) for s in args.later for it in sets[s] if it["class"] in args.also_initial_class
        ]
        for s, it in initial:
            paths = "|".join(str(Path(p).resolve()) for p in it["frames"])
            w.writerow([it["id"], it["class"], paths, names[s]])
    task = Task.create(args.task, classes, n_images, eye)
    added = task.add_csv(csv_path)
    print(f"setup: {added} examples in {time.perf_counter() - t0:.0f} s")
    print(json.dumps(task.counts(), indent=1))
    errors, warnings = task.check_dataset()
    for m in errors + warnings:
        print(("ERROR: " if m in errors else "warning: ") + m)
    t0 = time.perf_counter()
    r = task.train()
    print(f"\ntrained {r['version']} in {time.perf_counter() - t0:.1f} s: L2 {r['l2']}, T {r['T']}")
    print(format_report(r["test_metrics"], "Test report of the first judge"))

    # 2. use
    times, corrections, confirmations = [], 0, 0
    for s in args.later:
        for it in sets[s]:
            if it["class"] in args.also_initial_class:
                continue
            t = time.perf_counter()
            probs = task.classify(it["frames"], id=it["id"])
            times.append(time.perf_counter() - t)
            res = task.confirm(it["id"], it["class"], group=names[s])
            corrections += res["kind"] == "correction"
            confirmations += res["kind"] == "explicit"
            del probs
    if not times:
        return
    print(
        f"\nuse: {len(times)} new examples classified (median {statistics.median(times):.3f} s each), "
        f"{confirmations} confirmed, {corrections} corrected"
    )

    # 3. improve
    st = task.status()
    print(
        f"status: {st['new_since_last_attempt']} new, retrain at {st['needed']}, ready {st['ready']}"
    )
    t0 = time.perf_counter()
    out = task.improve()
    print(f"improve in {time.perf_counter() - t0:.1f} s: {json.dumps(out, indent=1)}")
    for v in task.versions():
        print(v)
    print(
        format_report(
            task.report(),
            f"Test report of the active judge ({task.active_version()}), today's test set",
        )
    )


if __name__ == "__main__":
    main()
