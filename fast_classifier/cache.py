"""Fingerprint memory: an image's fingerprint is computed once per eye, ever.

Keys are content hashes, never paths: a file is identified by the SHA-256 of
its bytes; an in-memory image by the SHA-256 of its pixels, size and mode. One
SQLite file per eye AND per version of the image preparation
(``images.PREP_VERSION``), so a fingerprint is never reused across a change of
either. The cache only stores fingerprints (768 numbers, ~3 KB), never images.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ._files import sha256_file
from .images import PREP_VERSION, ImageInput
from .params import EMBED_DIM


def image_key(src: ImageInput) -> str | None:
    """A content key for an image, or None when it cannot be computed (missing file)."""
    try:
        if isinstance(src, Image.Image):
            h = hashlib.sha256(f"{src.mode}:{src.size}".encode())
            h.update(src.tobytes())
            return "pix:" + h.hexdigest()
        if isinstance(src, np.ndarray):
            h = hashlib.sha256(f"{src.dtype}:{src.shape}".encode())
            h.update(np.ascontiguousarray(src).tobytes())
            return "arr:" + h.hexdigest()
        return "file:" + sha256_file(Path(src))
    except OSError:
        return None


def default_cache_path(home: Path, eye_id: str) -> Path:
    return home / "cache" / f"fingerprints-{eye_id[:16]}-prep{PREP_VERSION}.sqlite"


class FingerprintCache:
    """Thread-safe (one connection per operation, WAL)."""

    def __init__(self, path: Path, dim: int = EMBED_DIM) -> None:
        self.path = path
        self.dim = dim
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as con:
            con.execute("CREATE TABLE IF NOT EXISTS fp (key TEXT PRIMARY KEY, emb BLOB NOT NULL)")

    @contextmanager
    def _con(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA busy_timeout=30000")
            yield con
        finally:
            con.close()

    def get_many(self, keys: Sequence[str]) -> dict[str, NDArray[np.float32]]:
        out: dict[str, NDArray[np.float32]] = {}
        if not keys:
            return out
        with self._con() as con:
            for i in range(0, len(keys), 500):
                chunk = list(keys[i : i + 500])
                q = f"SELECT key, emb FROM fp WHERE key IN ({','.join('?' * len(chunk))})"  # noqa: S608
                for k, blob in con.execute(q, chunk):
                    out[k] = np.frombuffer(blob, dtype=np.float32).copy()
        return out

    def put_many(self, items: dict[str, NDArray[np.float32]]) -> None:
        if not items:
            return
        rows = [(k, np.ascontiguousarray(v, dtype=np.float32).tobytes()) for k, v in items.items()]
        with self._con() as con:
            con.execute("BEGIN IMMEDIATE")
            con.executemany("INSERT OR IGNORE INTO fp (key, emb) VALUES (?, ?)", rows)
            con.execute("COMMIT")

    def count(self) -> int:
        with self._con() as con:
            return int(con.execute("SELECT COUNT(*) FROM fp").fetchone()[0])
