"""The examples database of a task (SQLite): fingerprints + labels, never images.

Rules enforced here:
- an example's part (train / val / test) is assigned once and never changes;
- parts keep the 70 / 15 / 15 proportions class by class, counted separately
  for examples a person labelled (initial, explicit, correction) and for
  implicit confirmations (which go to train / val only: they are the old
  judge's own answers and would bias the test);
- a person's label wins over an implicit one; the latest person's label wins;
- every change bumps a sequence number, so the task knows what is "new".
One connection per operation (WAL, busy timeout): safe across threads.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import params as P

KINDS = ("initial", "explicit", "correction", "implicit")
HUMAN = ("initial", "explicit", "correction")
PARTS = ("train", "val", "test")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS examples (
  id TEXT PRIMARY KEY,
  label TEXT NOT NULL,
  grp TEXT,
  part TEXT NOT NULL CHECK (part IN ('train', 'val', 'test')),
  kind TEXT NOT NULL CHECK (kind IN ('initial', 'explicit', 'correction', 'implicit')),
  added_at TEXT NOT NULL,
  changed_at TEXT NOT NULL,
  changed_seq INTEGER NOT NULL,
  n_images INTEGER NOT NULL,
  emb BLOB NOT NULL,
  eye_id TEXT NOT NULL,
  sources TEXT,
  judge_version TEXT,
  judge_answer TEXT,
  judge_conf REAL
);
CREATE TABLE IF NOT EXISTS pending (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  n_images INTEGER NOT NULL,
  emb BLOB NOT NULL,
  eye_id TEXT NOT NULL,
  judge_version TEXT,
  answer TEXT,
  conf REAL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Row:
    id: str
    label: str
    group: str | None
    part: str
    kind: str
    changed_seq: int
    emb: NDArray[np.float32]
    judge_answer: str | None = None


@dataclass
class Pending:
    id: str
    emb: NDArray[np.float32]
    eye_id: str
    judge_version: str | None
    answer: str | None
    conf: float | None


class Store:
    def __init__(self, path: Path, dim: int = 768) -> None:
        self.path = path
        self.dim = dim
        with self._con() as con:
            con.executescript(_SCHEMA)  # executescript manages its own transaction

    @contextmanager
    def _con(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA busy_timeout=30000")
            yield con
        finally:
            con.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._con() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
                con.execute("COMMIT")
            except BaseException:
                if con.in_transaction:
                    con.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------ meta
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._con() as con:
            r = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return r[0] if r else default

    def set_meta(self, key: str, value: str) -> None:
        with self._tx() as con:
            con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    @staticmethod
    def _next_seq(con: sqlite3.Connection) -> int:
        r = con.execute("SELECT value FROM meta WHERE key = 'seq'").fetchone()
        seq = (int(r[0]) if r else 0) + 1
        con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('seq', ?)", (str(seq),))
        return seq

    def max_seq(self) -> int:
        return int(self.get_meta("seq", "0") or 0)

    # ------------------------------------------------------------ examples
    @staticmethod
    def _assign_part(con: sqlite3.Connection, label: str, kind: str) -> str:
        human = kind in HUMAN
        kinds = HUMAN if human else ("implicit",)
        allowed = PARTS if human else ("train", "val")
        q = f"SELECT part, COUNT(*) FROM examples WHERE label = ? AND kind IN ({','.join('?' * len(kinds))}) GROUP BY part"  # noqa: S608 - placeholders only
        counts = dict(con.execute(q, (label, *kinds)).fetchall())
        total_frac = sum(P.SPLIT[p] for p in allowed)
        n = sum(counts.get(p, 0) for p in allowed)
        deficits = [
            (P.SPLIT[p] / total_frac * (n + 1) - counts.get(p, 0), -i, p)
            for i, p in enumerate(allowed)
        ]
        return max(deficits)[2]

    def upsert(
        self,
        id_: str,
        label: str,
        kind: str,
        emb: NDArray[np.float32],
        eye_id: str,
        group: str | None = None,
        sources: list[dict[str, str]] | None = None,
        judge: tuple[str | None, str | None, float | None] = (None, None, None),
    ) -> str:
        """Add or update an example. Returns:
        'added'     new example (a part is assigned, for ever);
        'updated'   the label changed (counts as new for retraining);
        'confirmed' same label, an implicit one now confirmed by a person;
        'unchanged' same label, nothing to do;
        'kept'      an implicit confirmation did not override a person's label."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        e = np.ascontiguousarray(emb, dtype=np.float32)
        if e.ndim != 2 or e.shape[1] != self.dim:
            raise ValueError(f"fingerprints must be (n, {self.dim}), got {e.shape}")
        with self._tx() as con:
            old = con.execute("SELECT label, kind FROM examples WHERE id = ?", (id_,)).fetchone()
            if old:
                old_label, old_kind = old
                if kind == "implicit" and old_kind in HUMAN:
                    return "kept"
                if old_label == label:
                    if old_kind == "implicit" and kind in HUMAN:
                        con.execute(
                            "UPDATE examples SET kind = ?, changed_at = ? WHERE id = ?",
                            (kind, now(), id_),
                        )
                        return "confirmed"
                    return "unchanged"
                con.execute(
                    "UPDATE examples SET label = ?, kind = ?, changed_at = ?, changed_seq = ? WHERE id = ?",
                    (label, kind, now(), self._next_seq(con), id_),
                )
                return "updated"
            part = self._assign_part(con, label, kind)
            t = now()
            con.execute(
                "INSERT INTO examples (id, label, grp, part, kind, added_at, changed_at, changed_seq, n_images, emb,"
                " eye_id, sources, judge_version, judge_answer, judge_conf) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    id_,
                    label,
                    group,
                    part,
                    kind,
                    t,
                    t,
                    self._next_seq(con),
                    e.shape[0],
                    e.tobytes(),
                    eye_id,
                    json.dumps(sources) if sources else None,
                    *judge,
                ),
            )
            return "added"

    def rows(self, parts: tuple[str, ...] = PARTS, max_seq: int | None = None) -> list[Row]:
        q = f"SELECT id, label, grp, part, kind, changed_seq, n_images, emb, judge_answer FROM examples WHERE part IN ({','.join('?' * len(parts))})"  # noqa: S608
        args: list[object] = list(parts)
        if max_seq is not None:
            q += " AND changed_seq <= ?"
            args.append(max_seq)
        with self._con() as con:
            res = con.execute(q + " ORDER BY id", args).fetchall()
        return [
            Row(
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                np.frombuffer(r[7], dtype=np.float32).reshape(r[6], self.dim),
                r[8],
            )
            for r in res
        ]

    def counts(self) -> dict[str, dict[str, int]]:
        """label -> {train, val, test, total, implicit}."""
        with self._con() as con:
            res = con.execute(
                "SELECT label, part, kind, COUNT(*) FROM examples GROUP BY label, part, kind"
            ).fetchall()
        out: dict[str, dict[str, int]] = {}
        for label, part, kind, n in res:
            c = out.setdefault(label, {"train": 0, "val": 0, "test": 0, "total": 0, "implicit": 0})
            c[part] += n
            c["total"] += n
            if kind == "implicit":
                c["implicit"] += n
        return out

    def changed_since(self, seq: int) -> int:
        with self._con() as con:
            return int(
                con.execute(
                    "SELECT COUNT(*) FROM examples WHERE changed_seq > ?", (seq,)
                ).fetchone()[0]
            )

    def total(self) -> int:
        with self._con() as con:
            return int(con.execute("SELECT COUNT(*) FROM examples").fetchone()[0])

    # ------------------------------------------------------------ pending
    def put_pending(
        self,
        id_: str,
        emb: NDArray[np.float32],
        eye_id: str,
        judge_version: str | None,
        answer: str | None,
        conf: float | None,
    ) -> None:
        e = np.ascontiguousarray(emb, dtype=np.float32)
        with self._tx() as con:
            con.execute(
                "INSERT OR REPLACE INTO pending (id, created_at, n_images, emb, eye_id, judge_version, answer, conf)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (id_, now(), e.shape[0], e.tobytes(), eye_id, judge_version, answer, conf),
            )

    def get_pending(self, id_: str) -> Pending | None:
        with self._con() as con:
            r = con.execute(
                "SELECT n_images, emb, eye_id, judge_version, answer, conf FROM pending WHERE id = ?",
                (id_,),
            ).fetchone()
        if not r:
            return None
        emb = np.frombuffer(r[1], dtype=np.float32).reshape(r[0], self.dim)
        return Pending(id_, emb, r[2], r[3], r[4], r[5])

    def delete_pending(self, id_: str) -> None:
        with self._tx() as con:
            con.execute("DELETE FROM pending WHERE id = ?", (id_,))

    def take_pending(self, id_: str) -> Pending | None:
        with self._tx() as con:
            r = con.execute(
                "SELECT n_images, emb, eye_id, judge_version, answer, conf FROM pending WHERE id = ?",
                (id_,),
            ).fetchone()
            if not r:
                return None
            con.execute("DELETE FROM pending WHERE id = ?", (id_,))
        return Pending(
            id_,
            np.frombuffer(r[1], dtype=np.float32).reshape(r[0], self.dim),
            r[2],
            r[3],
            r[4],
            r[5],
        )

    def purge_pending(self, days: int = P.PENDING_DAYS) -> int:
        limit = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
        with self._tx() as con:
            return con.execute("DELETE FROM pending WHERE created_at < ?", (limit,)).rowcount

    def pending_count(self) -> int:
        with self._con() as con:
            return int(con.execute("SELECT COUNT(*) FROM pending").fetchone()[0])
