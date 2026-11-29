"""Remove the build metadata from an eye, keeping its identity (development only).

    uv run --no-project --with onnx==1.23.2 --with-editable . python tools/clean_eye.py <eye> <out>
        [--images <folder>]

PyTorch's ONNX export stores, for every node, where it came from: Python
stack traces with the absolute paths of the computer that built it, module
names, FX node names. ONNX Runtime never reads them. This tool:

  1. verifies the source eye (SHA-256 of every file);
  2. removes every metadata entry and doc string from the model, the graph,
     its nodes, inputs, outputs and value infos (the weights and the
     operations are not touched);
  3. REFUSES to write the result if any absolute path or stack trace is left
     in the bytes, or if the graph changed beyond the metadata;
  4. runs the source eye and the cleaned eye on the same images through the
     package (synthetic images of many shapes, plus every image in
     ``--images``) and REFUSES unless every fingerprint is identical, bit for
     bit;
  5. writes the cleaned eye with a manifest that keeps the source eye's
     ``eye_id``: tasks, judges and fingerprint memories made with the source
     eye keep working, because the network is the same.

``strip_build_metadata`` is also used by ``build_eye.py``, so new eyes are
built clean.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_classifier._files import sha256_file
from fast_classifier.eye import EYE_FILES, MANIFEST, Eye, eye_id_of, verify

# Words of a path of the building computer, or of a stack trace. Specific words
# only: two random weight bytes easily look like "X:\".
LEAKS = re.compile(
    rb'ivan1|Progetti|Desktop|AppData|\\Users\\|/home/|/Users/|File "|site-packages|\.py", line',
    re.IGNORECASE,
)


def strip_build_metadata(model: onnx.ModelProto) -> int:
    """Clear doc strings and metadata entries everywhere; returns how many were removed."""
    removed = 0

    def clear(obj: Any) -> None:
        nonlocal removed
        if hasattr(obj, "metadata_props"):
            removed += len(obj.metadata_props)
            del obj.metadata_props[:]
        if getattr(obj, "doc_string", ""):
            removed += 1
            obj.doc_string = ""

    def graph(g: onnx.GraphProto) -> None:
        clear(g)
        for coll in (g.input, g.output, g.value_info, g.initializer):
            for x in coll:
                clear(x)
        for n in g.node:
            clear(n)
            for a in n.attribute:
                if a.HasField("g"):
                    graph(a.g)
                for s in a.graphs:
                    graph(s)

    clear(model)
    graph(model.graph)
    for f in model.functions:
        clear(f)
        for n in f.node:
            clear(n)
    return removed


def _skeleton(model: onnx.ModelProto) -> bytes:
    """The model with its metadata removed: what must not change."""
    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    strip_build_metadata(copy)
    return copy.SerializeToString(deterministic=True)


def _images(folder: Path | None) -> list[Image.Image | Path]:
    rng = np.random.default_rng(11)
    sizes = [(640, 1138), (1138, 640), (640, 427), (500, 500), (120, 1500), (1500, 120)]
    sizes += [(33, 47), (16, 16), (3000, 2000), (1080, 1920), (721, 403), (64, 96)]
    out: list[Image.Image | Path] = [
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for w, h in sizes
    ]
    if folder:
        out += sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("eye", type=Path, help="the eye folder to clean")
    ap.add_argument("out", type=Path, help="where to write the cleaned eye (must not exist)")
    ap.add_argument("--images", type=Path, help="a folder of real images to compare on too")
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists: choose a new folder")

    source = verify(args.eye, force=True)
    model = onnx.load(str(args.eye / "eye.onnx"))
    before = _skeleton(model)
    removed = strip_build_metadata(model)
    work = args.out.with_name(args.out.name + ".work")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    onnx.save(model, str(work / "eye.onnx"))
    data = (work / "eye.onnx").read_bytes()
    leaks = LEAKS.findall(data)
    assert not leaks, f"refusing: {len(leaks)} path-like strings left, e.g. {leaks[:3]}"
    assert _skeleton(onnx.load(str(work / "eye.onnx"))) == before, "refusing: the graph changed"
    shutil.copy2(args.eye / "positions.npz", work / "positions.npz")

    manifest = json.loads((args.eye / MANIFEST).read_text(encoding="utf-8"))
    old_id = eye_id_of(source)
    for name in EYE_FILES:
        manifest["files"][name] = {
            "sha256": sha256_file(work / name),
            "size": (work / name).stat().st_size,
        }
    manifest["eye_id"] = old_id
    (work / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    # fingerprints: source vs cleaned, bit for bit, through the package
    imgs = _images(args.images)
    a = Eye(args.eye, cache=False).embed(imgs)
    b = Eye(work, cache=False).embed(imgs)
    assert a.shape == b.shape and np.array_equal(a, b), (
        f"refusing: fingerprints differ (max {np.abs(a - b).max():.2e})"
    )
    manifest["cleaned"] = {
        "removed": "build metadata (export provenance: stack traces, module and node names)",
        "entries_removed": removed,
        "same_network_as": old_id,
        "check": f"identical fingerprints, bit for bit, on {len(imgs)} images",
        "onnx": onnx.__version__,
    }
    (work / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    verify(work, force=True)
    work.rename(args.out)
    print(
        f"clean eye written to {args.out}: {removed} metadata entries removed, "
        f"{len(data) / 1e6:.1f} MB, identical fingerprints on {len(imgs)} images, "
        f"eye_id kept {old_id[:12]}... (file sha256 {manifest['files']['eye.onnx']['sha256'][:12]}...)"
    )


if __name__ == "__main__":
    main()
