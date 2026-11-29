"""The eye: SigLIP 2 NaFlex (image half) on ONNX Runtime. Images -> fingerprints.

An eye is a folder with three files, all produced by ``tools/build_eye.py``:

    manifest.json   name, source, licence, embedding size, SHA-256 and size of each file
    eye.onnx        the network (patches + positions + mask -> pooled 768-d output)
    positions.npz   the 16 x 16 position map and the resize matrices A[1..256]

The eye's identity (``eye_id``) is the SHA-256 of ``eye.onnx``: a judge records
it and is refused by any other eye. A manifest may carry an ``eye_id`` of its
own: the identity of the eye it was cleaned from, written only by
``tools/clean_eye.py`` after it proved the network gives identical fingerprints
(the bytes differ only in build metadata). Files are verified with SHA-256 when
installed or downloaded, and again whenever their size or timestamp changes.
PyTorch is never imported here.

The official eye is attached to a GitHub release (``OFFICIAL_EYE``: its URL and
the SHA-256 of both files are pinned here). When the default eye folder is
empty, ``Eye.open()`` downloads it once; after that no network is ever used.
``FAST_CLASSIFIER_OFFLINE=1`` (or ``download=False``) turns that off.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._files import read_json, sha256_file, write_json
from .cache import FingerprintCache, default_cache_path, image_key
from .errors import EyeError
from .images import ImageInput, load_image, prepare
from .params import EMBED_DIM
from .positions import Positions

MANIFEST = "manifest.json"
EYE_FILES = ("eye.onnx", "positions.npz")
_STAMP = ".verified.json"
BATCH = 16  # images per ONNX call when embedding many

# The official eye: a folder URL holding the three files, and the SHA-256 all
# three must have (the manifest too: it carries the identity). A downloaded eye
# with any other content is refused. It is the eye 1ad06001... (the one every
# result in the README was measured with) with its build metadata removed.
OFFICIAL_EYE: dict[str, Any] = {
    # the eye is attached to the v0.1.0 release; later versions use the same eye
    "url": "https://github.com/ArtiomIV/fast-classifier/releases/download/v0.1.0",
    "eye_id": "1ad060017f76356e193a78e2b7f7ea8bddd7867a8834e031e3e4e68c44016e02",
    "sha256": {
        "eye.onnx": "ef9c9c74b19ac967bf49ad510bffb0b3675b1a2fdebf041627b78574ae5e717f",
        "positions.npz": "5b076e42d3e76ca69a295b141b690259512c2e83973c6d7622984934883c5db7",
        MANIFEST: "0e3a860727a05326a7456630c59995ac43b27b37cf1696daedd8d395203a654e",
    },
    "size_mb": 374,
}
OFFLINE_ENV = "FAST_CLASSIFIER_OFFLINE"

Progress = Callable[[str, int, int], None]  # (file name, bytes done, bytes total; 0 = unknown)

log = logging.getLogger("fast_classifier")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_ensure_lock = threading.Lock()  # two threads opening the eye at first use: one download


def default_home() -> Path:
    """Where the tool keeps its data: $FAST_CLASSIFIER_HOME, else the platform's user data dir."""
    env = os.environ.get("FAST_CLASSIFIER_HOME")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "fast-classifier"


def default_eye_dir() -> Path:
    return default_home() / "eye"


def _read_manifest(folder: Path) -> dict[str, Any]:
    path = folder / MANIFEST
    if not path.is_file():
        raise EyeError(
            f"no eye at {folder} (missing {MANIFEST}): run `fast-classifier eye download`"
        )
    try:
        m = read_json(path)
        for name in EYE_FILES:
            f = m["files"][name]
            if not isinstance(f["sha256"], str) or not isinstance(f["size"], int):
                raise TypeError(name)
        if "eye_id" in m and not (isinstance(m["eye_id"], str) and _HEX64.fullmatch(m["eye_id"])):
            raise TypeError("eye_id")
    except (ValueError, KeyError, TypeError) as e:
        raise EyeError(f"malformed eye manifest {path}: {e}") from e
    return dict(m)


def eye_id_of(manifest: Mapping[str, Any]) -> str:
    """The eye's identity: the manifest's ``eye_id`` if any, else the SHA-256 of eye.onnx."""
    return str(manifest.get("eye_id") or manifest["files"]["eye.onnx"]["sha256"])


def verify(folder: Path, force: bool = False) -> dict[str, Any]:
    """Check every eye file against the manifest (size + SHA-256). Returns the manifest.

    A full hash is skipped only when a previous verification of exactly these
    files (same size and modification time) is on record and ``force`` is False.
    """
    m = _read_manifest(folder)
    state = {}
    for name in EYE_FILES:
        p = folder / name
        if not p.is_file():
            raise EyeError(f"eye file missing: {p}")
        st = p.stat()
        if st.st_size != m["files"][name]["size"]:
            raise EyeError(
                f"eye file {p} has size {st.st_size}, expected {m['files'][name]['size']}"
            )
        state[name] = [st.st_size, st.st_mtime_ns]
    stamp = folder / _STAMP
    if not force and stamp.is_file():
        try:
            if read_json(stamp) == {"manifest": m["files"], "state": state}:
                return m
        except ValueError:
            pass
    for name in EYE_FILES:
        got = sha256_file(folder / name)
        if got != m["files"][name]["sha256"]:
            raise EyeError(
                f"eye file {folder / name} is damaged or not the published one (SHA-256 mismatch)"
            )
    write_json(stamp, {"manifest": m["files"], "state": state})
    return m


def install_from(source: Path, dest: Path | None = None) -> Path:
    """Copy an eye from a local folder (e.g. a downloaded release) and verify it."""
    dest = dest or default_eye_dir()
    verify(source, force=True)
    tmp = dest.with_name(dest.name + ".installing")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name in (*EYE_FILES, MANIFEST):
        shutil.copy2(source / name, tmp / name)
    verify(tmp, force=True)
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return dest


def download(
    base_url: str,
    dest: Path | None = None,
    expected_eye_id: str | None = None,
    expected_sha256: Mapping[str, str] | None = None,
    progress: Progress | None = None,
) -> Path:
    """Download an eye from ``base_url`` (a folder URL holding the three files).

    Interrupted downloads resume (HTTP Range). Every file is verified with
    SHA-256 against the manifest; ``expected_eye_id`` (the network) or
    ``expected_sha256`` (file name -> SHA-256, the manifest included) pin the
    manifest itself, so a server cannot swap the files or the identity. Only http(s) URLs are accepted.
    """
    if not base_url.startswith(("https://", "http://")):
        raise EyeError(f"refusing eye URL {base_url!r}: only http(s)")
    dest = dest or default_eye_dir()
    tmp = dest.with_name(dest.name + ".downloading")
    tmp.mkdir(parents=True, exist_ok=True)
    base = base_url.rstrip("/") + "/"
    _fetch(base + MANIFEST, tmp / MANIFEST, resume=False)
    m = _read_manifest(tmp)
    if expected_eye_id and eye_id_of(m) != expected_eye_id:
        raise EyeError("the eye at this URL is not the expected one (eye_id mismatch)")
    for name, sha in (expected_sha256 or {}).items():
        got = (
            sha256_file(tmp / MANIFEST)
            if name == MANIFEST
            else m["files"].get(name, {}).get("sha256")
        )
        if got != sha:
            raise EyeError(f"the eye at this URL is not the expected one ({name} mismatch)")
    for name in EYE_FILES:
        _fetch(base + name, tmp / name, resume=True, progress=progress)
    verify(tmp, force=True)
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return dest


def download_official(dest: Path | None = None, progress: Progress | None = None) -> Path:
    """Download the official eye (``OFFICIAL_EYE``), every file pinned by SHA-256."""
    return download(
        OFFICIAL_EYE["url"],
        dest,
        expected_eye_id=OFFICIAL_EYE["eye_id"],
        expected_sha256=OFFICIAL_EYE["sha256"],
        progress=progress,
    )


def offline() -> bool:
    """True when $FAST_CLASSIFIER_OFFLINE is set to anything but '', '0' or 'false'."""
    return os.environ.get(OFFLINE_ENV, "").strip().lower() not in ("", "0", "false", "no")


def ensure_eye(download: bool = True, progress: Progress | None = None) -> Path:
    """The default eye folder, downloading the official eye first if it is not there.

    Nothing is downloaded when an eye is already installed (even a damaged one:
    ``verify`` reports it), with ``download=False`` or with $FAST_CLASSIFIER_OFFLINE.
    """
    with _ensure_lock:
        return _ensure_eye(download, progress)


def _ensure_eye(download: bool, progress: Progress | None) -> Path:
    folder = default_eye_dir()
    if (folder / MANIFEST).is_file():
        return folder
    if not download or offline():
        raise EyeError(
            f"no eye at {folder}: run `fast-classifier eye download` once "
            f"(automatic download is off{' because ' + OFFLINE_ENV + ' is set' if offline() else ''})"
        )
    log.warning(
        "fast-classifier: downloading the eye (%d MB, only once) from %s to %s",
        OFFICIAL_EYE["size_mb"],
        OFFICIAL_EYE["url"],
        folder,
    )
    return download_official(folder, progress)


def _fetch(url: str, path: Path, resume: bool, progress: Progress | None = None) -> None:
    part = path.with_name(path.name + ".part")
    start = part.stat().st_size if resume and part.exists() else 0
    req = urllib.request.Request(url)  # noqa: S310 - scheme checked by download()
    if start:
        req.add_header("Range", f"bytes={start}-")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
            ranged = bool(start) and r.status == 206  # 200 = server ignored Range
            done = start if ranged else 0
            length = r.headers.get("Content-Length")
            total = done + int(length) if length and length.isdigit() else 0
            with part.open("ab" if ranged else "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(path.name, done, total)
    except urllib.error.HTTPError as e:
        # 416 on a resume: the .part file is already complete (SHA-256 decides later)
        if not (start and e.code == 416):
            raise EyeError(f"download failed for {url}: {e} (run again to resume)") from e
    except OSError as e:
        raise EyeError(f"download failed for {url}: {e} (run again to resume)") from e
    os.replace(part, path)


class Eye:
    """A verified eye, ready to turn images into fingerprints. Thread-safe for ``embed``."""

    def __init__(self, folder: Path, threads: int | None = None, cache: bool = True) -> None:
        """``threads``: CPU threads for the network (default: all cores; fewer keeps the
        computer usable). ``cache``: remember fingerprints (default on, see cache.py)."""
        import onnxruntime as ort  # local import keeps `import fast_classifier` light

        self.folder = folder
        self.manifest = verify(folder)
        self.id: str = eye_id_of(self.manifest)
        self.positions = Positions.load(folder / "positions.npz")
        self.cache: FingerprintCache | None = None
        if cache:
            try:
                self.cache = FingerprintCache(default_cache_path(default_home(), self.id))
            except (OSError, sqlite3.Error):
                self.cache = None  # no writable data folder: work without memory
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        try:
            self._session = ort.InferenceSession(
                str(folder / "eye.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        except Exception as e:  # onnxruntime raises its own exception types
            raise EyeError(f"cannot load {folder / 'eye.onnx'}: {e}") from e

    @classmethod
    def open(
        cls,
        folder: Path | None = None,
        threads: int | None = None,
        cache: bool = True,
        download: bool = True,
        progress: Progress | None = None,
    ) -> Eye:
        """The eye in ``folder``, or the installed one. Without ``folder``, a missing
        eye is downloaded once (see ``ensure_eye``); a given folder never is."""
        return cls(folder or ensure_eye(download, progress), threads, cache)

    def embed(self, images: Sequence[ImageInput]) -> NDArray[np.float32]:
        """Images -> (n, 768) fingerprints, each of length 1. Images already seen by
        this eye come from the fingerprint memory; only the new ones are computed."""
        if len(images) == 0:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        if self.cache is None:
            return self._compute(images)
        keys = [image_key(x) for x in images]
        known = self.cache.get_many([k for k in keys if k is not None])
        todo = [i for i, k in enumerate(keys) if k is None or k not in known]
        out = np.empty((len(images), EMBED_DIM), dtype=np.float32)
        if todo:
            fresh = self._compute([images[i] for i in todo])
            new: dict[str, NDArray[np.float32]] = {}
            for i, e in zip(todo, fresh, strict=True):
                out[i] = e
                if keys[i] is not None:
                    new[str(keys[i])] = e
            self.cache.put_many(new)
        for i, k in enumerate(keys):
            if k is not None and k in known:
                out[i] = known[k]
        return out

    def _compute(self, images: Sequence[ImageInput]) -> NDArray[np.float32]:
        """Run the network on the images, BATCH at a time."""
        out = []
        for i in range(0, len(images), BATCH):
            batch = [prepare(load_image(x)) for x in images[i : i + BATCH]]
            feed = {
                "patches": np.stack([b[0] for b in batch]),
                "pos": np.stack([self.positions.resized(*b[2]) for b in batch]),
                "mask": np.stack([b[1] for b in batch]),
            }
            e = np.asarray(self._session.run(None, feed)[0], dtype=np.float32)
            out.append(e / np.linalg.norm(e, axis=-1, keepdims=True))
        return np.concatenate(out)
