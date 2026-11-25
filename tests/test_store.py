from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest

from fast_classifier.store import Store


def emb(n: int = 3, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, 768)).astype(np.float32)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "examples.sqlite")


def test_parts_keep_proportions_per_class(store: Store) -> None:
    for i in range(100):
        store.upsert(f"a{i}", "a", "initial", emb(seed=i), "eye")
    for i in range(20):
        store.upsert(f"b{i}", "b", "initial", emb(seed=i), "eye")
    c = store.counts()
    assert (c["a"]["train"], c["a"]["val"], c["a"]["test"]) == (70, 15, 15)
    assert (c["b"]["train"], c["b"]["val"], c["b"]["test"]) == (14, 3, 3)


def test_implicit_never_in_test_and_not_counted_with_people(store: Store) -> None:
    for i in range(60):
        store.upsert(f"i{i}", "a", "implicit", emb(seed=i), "eye")
    for i in range(20):
        store.upsert(f"h{i}", "a", "explicit", emb(seed=i), "eye")
    rows = store.rows()
    assert not [r for r in rows if r.kind == "implicit" and r.part == "test"]
    human = [r for r in rows if r.kind != "implicit"]
    assert sum(r.part == "test" for r in human) == 3  # 15 % of the 20 human examples


def test_upsert_statuses_and_permanent_part(store: Store) -> None:
    assert store.upsert("x", "a", "implicit", emb(), "eye") == "added"
    part = store.rows()[0].part
    seq = store.max_seq()
    assert store.upsert("x", "a", "implicit", emb(), "eye") == "unchanged"
    assert store.upsert("x", "a", "explicit", emb(), "eye") == "confirmed"
    assert store.max_seq() == seq  # same label: not "new" for retraining
    assert store.upsert("x", "a", "implicit", emb(), "eye") == "kept"
    assert store.upsert("x", "b", "implicit", emb(), "eye") == "kept"  # a person's label wins
    assert store.upsert("x", "b", "correction", emb(), "eye") == "updated"
    r = store.rows()[0]
    assert (r.label, r.kind, r.part) == ("b", "correction", part)
    assert store.changed_since(seq) == 1


def test_bad_kind_and_shape(store: Store) -> None:
    with pytest.raises(ValueError):
        store.upsert("x", "a", "guess", emb(), "eye")
    with pytest.raises(ValueError):
        store.upsert("x", "a", "explicit", np.zeros((3, 10), dtype=np.float32), "eye")


def test_pending_lifecycle(store: Store) -> None:
    store.put_pending("p", emb(2), "eye", "v001", "a", 0.7)
    assert store.pending_count() == 1
    p = store.take_pending("p")
    assert p is not None and p.answer == "a" and p.emb.shape == (2, 768)
    assert store.take_pending("p") is None
    store.put_pending("old", emb(), "eye", "v001", "a", 0.5)
    con = sqlite3.connect(store.path)
    con.execute("UPDATE pending SET created_at = '2000-01-01T00:00:00+00:00'")
    con.commit()
    con.close()
    assert store.purge_pending() == 1


def test_fingerprints_roundtrip(store: Store) -> None:
    e = emb(3, 5)
    store.upsert("x", "a", "initial", e, "eye", group="g1", sources=["/a.jpg"])
    r = store.rows()[0]
    assert np.array_equal(r.emb, e) and r.group == "g1"


def test_concurrent_writers(store: Store) -> None:
    errors: list[BaseException] = []

    def work(t: int) -> None:
        try:
            for i in range(25):
                store.upsert(f"t{t}-{i}", "ab"[i % 2], "explicit", emb(seed=i), "eye")
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and store.total() == 200 and store.max_seq() == 200
