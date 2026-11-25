from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fast_classifier import eye as E
from fast_classifier._files import sha256_file
from fast_classifier.errors import EyeError, ImageError


def make_fake_eye_folder(folder: Path, payload: bytes = b"onnx-bytes") -> Path:
    """An eye folder with the right structure but dummy content (verification tests only)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "eye.onnx").write_bytes(payload)
    (folder / "positions.npz").write_bytes(b"positions-bytes")
    files = {
        n: {"sha256": sha256_file(folder / n), "size": (folder / n).stat().st_size}
        for n in E.EYE_FILES
    }
    (folder / E.MANIFEST).write_text(json.dumps({"name": "fake", "files": files}), encoding="utf-8")
    return folder


def test_verify_accepts_and_caches(tmp_path: Path) -> None:
    f = make_fake_eye_folder(tmp_path / "eye")
    m = E.verify(f)
    assert m["files"]["eye.onnx"]["sha256"] == sha256_file(f / "eye.onnx")
    assert (f / ".verified.json").is_file()
    E.verify(f)  # second time uses the stamp


def test_verify_detects_damage_even_with_same_size(tmp_path: Path) -> None:
    f = make_fake_eye_folder(tmp_path / "eye")
    E.verify(f)
    (f / "eye.onnx").write_bytes(b"ONNX-bytes")  # same size, different content, new mtime
    with pytest.raises(EyeError, match="SHA-256"):
        E.verify(f)


def test_verify_detects_size_and_missing(tmp_path: Path) -> None:
    f = make_fake_eye_folder(tmp_path / "eye")
    (f / "positions.npz").write_bytes(b"short")
    with pytest.raises(EyeError, match="size"):
        E.verify(f)
    (f / "positions.npz").unlink()
    with pytest.raises(EyeError, match="missing"):
        E.verify(f)
    with pytest.raises(EyeError, match="no eye"):
        E.verify(tmp_path / "nowhere")


def test_install_from_copies_and_verifies(tmp_path: Path) -> None:
    src = make_fake_eye_folder(tmp_path / "src")
    dest = E.install_from(src, tmp_path / "home" / "eye")
    assert sha256_file(dest / "eye.onnx") == sha256_file(src / "eye.onnx")
    bad = make_fake_eye_folder(tmp_path / "bad")
    (bad / "eye.onnx").write_bytes(b"tampered!!")
    with pytest.raises(EyeError):
        E.install_from(bad, tmp_path / "home2" / "eye")
    assert not (tmp_path / "home2" / "eye").exists()


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    root = tmp_path / "www"
    make_fake_eye_folder(root / "eye-v1", payload=b"x" * 50_000)
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/eye-v1", root / "eye-v1"
    httpd.shutdown()


def test_download_verifies_and_pins(server: tuple[str, Path], tmp_path: Path) -> None:
    url, src = server
    dest = E.download(url, tmp_path / "eye")
    assert sha256_file(dest / "eye.onnx") == sha256_file(src / "eye.onnx")
    with pytest.raises(EyeError, match="eye_id"):
        E.download(url, tmp_path / "eye2", expected_eye_id="0" * 64)


def test_download_refuses_other_schemes(tmp_path: Path) -> None:
    with pytest.raises(EyeError, match="only http"):
        E.download("file:///etc/passwd", tmp_path / "eye")


def test_default_home_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FAST_CLASSIFIER_HOME", str(tmp_path))
    assert E.default_eye_dir() == tmp_path / "eye"


# ---------------------------------------------------------------- real eye (opt-in)
def _img(w: int, h: int, seed: int) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def test_real_eye_fingerprints(real_eye_dir: Path) -> None:
    eye = E.Eye.open(real_eye_dir)
    imgs = [_img(640, 1138, 1), _img(1138, 640, 2), _img(640, 427, 3), _img(500, 500, 4)]
    e = eye.embed(imgs)
    assert e.shape == (4, 768) and e.dtype == np.float32
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-5)
    # batching does not change a fingerprint
    one_by_one = np.concatenate([eye.embed([i]) for i in imgs])
    assert np.abs(e - one_by_one).max() < 1e-4
    many = eye.embed(imgs * 5)  # 20 images: more than one ONNX batch
    assert np.abs(many[16:20] - e).max() < 1e-4
    assert eye.embed([]).shape == (0, 768)
    with pytest.raises(ImageError):
        eye.embed([Image.new("RGB", (10, 2000))])


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Answers Range requests: 206 for a partial file, 416 past the end."""

    def do_GET(self) -> None:
        rng = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        if not rng or not path.is_file():
            return super().do_GET()
        start = int(rng.split("=")[1].rstrip("-"))
        data = path.read_bytes()
        if start >= len(data):
            self.send_response(416)
            self.end_headers()
            return None
        self.send_response(206)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])
        return None


def test_download_resumes_and_survives_a_complete_part(tmp_path: Path) -> None:
    root = tmp_path / "www"
    src = make_fake_eye_folder(root / "eye-v1", payload=b"y" * 40_000)
    handler = partial(_RangeHandler, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/eye-v1"
    try:
        tmp = tmp_path / "eye.downloading"
        tmp.mkdir()
        (tmp / "eye.onnx.part").write_bytes((src / "eye.onnx").read_bytes()[:15_000])  # interrupted
        (tmp / "positions.npz.part").write_bytes((src / "positions.npz").read_bytes())  # complete
        dest = E.download(url, tmp_path / "eye")
        assert sha256_file(dest / "eye.onnx") == sha256_file(src / "eye.onnx")
    finally:
        httpd.shutdown()
