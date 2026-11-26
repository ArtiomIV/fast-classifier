"""Fill the fingerprint memory from an existing task (no image is read, nothing computed).

    uv run python tools/seed_cache_from_task.py <task folder> [<eye folder>]

Every example stores its fingerprints and, for file inputs, each image's
SHA-256 in the same order: those pairs go into the memory of the task's eye.
Useful after upgrading the tool, or to reuse the work of one task in another.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_classifier.cache import FingerprintCache, default_cache_path
from fast_classifier.eye import default_home
from fast_classifier.task import DB, TASK_FILE


def main() -> None:
    task = Path(sys.argv[1])
    eye_id = json.loads((task / TASK_FILE).read_text(encoding="utf-8"))["eye_id"]
    cache = FingerprintCache(default_cache_path(default_home(), eye_id))
    con = sqlite3.connect(f"file:{(task / DB).as_posix()}?mode=ro", uri=True)
    items: dict[str, np.ndarray] = {}
    skipped = 0
    for n_images, blob, sources in con.execute("SELECT n_images, emb, sources FROM examples"):
        src = json.loads(sources) if sources else []
        emb = np.frombuffer(blob, dtype=np.float32).reshape(n_images, -1)
        if len(src) != n_images or not all(isinstance(s, dict) and "sha256" in s for s in src):
            skipped += 1
            continue
        for s, e in zip(src, emb, strict=True):
            items["file:" + s["sha256"]] = e
    con.close()
    before = cache.count()
    cache.put_many(items)
    print(
        f"{len(items)} fingerprints offered, {cache.count() - before} new in the memory "
        f"({cache.count()} in total); {skipped} examples without usable sources"
    )


if __name__ == "__main__":
    main()
