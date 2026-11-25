"""Small file helpers: SHA-256, atomic writes, safe names."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

_NAME = re.compile(r"^\w[\w .-]{0,63}$")  # \w is Unicode-aware: accented letters are fine


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def safe_name(name: str, what: str = "name") -> str:
    """A name used for files or classes: no separators, no '..', no control chars."""
    if not isinstance(name, str) or not _NAME.match(name) or ".." in name:
        raise ValueError(
            f"invalid {what} {name!r}: use letters, digits, space, '_', '-', '.', 1-64 chars, "
            "starting with a letter, digit or '_'"
        )
    return name


def write_atomic(path: Path, data: bytes, retries: int = 20) -> None:
    """Write a file so readers see either the old or the new content, never half.

    On Windows os.replace can fail with PermissionError while another thread
    has the file open: retry for a short while.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(retries):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(0.05)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path: Path, obj: Any) -> None:
    write_atomic(path, (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


def read_json(path: Path, retries: int = 20) -> Any:
    for attempt in range(retries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.05)
    raise AssertionError("unreachable")
