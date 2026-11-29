"""The eye factory (development only: needs the `factory` group, i.e. PyTorch).

    uv sync --group factory
    uv run python tools/build_eye.py <out dir> [--model google/siglip2-base-patch16-naflex]

Builds an eye folder from SigLIP 2 NaFlex:
  1. keeps the image half only;
  2. computes the 1-D position resize matrices A[1..256] WITH PYTORCH ITSELF
     (basis vectors along the width: along the height, with a 1-pixel-wide
     input, PyTorch's antialias kernel takes another path);
  3. exports the network to ONNX with the positions as an input (the resize
     depends on each image's grid and stays outside the graph);
  4. checks, and REFUSES to write the eye if any check fails:
     - positions: equal to PyTorch's own resize on every grid >= 2 patches wide
     - preparation: the package's numpy code equal to transformers' processor
     - network: the export wrapper equal to transformers' model
     - ONNX Runtime equal to PyTorch at batch sizes 1, 2, 5, 16, mixed shapes
  5. writes manifest.json (SHA-256 and size of every file, checks, versions).

The model is read from the Hugging Face cache (set HF_HUB_OFFLINE=1 to make
sure nothing is downloaded).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # clean_eye
from fast_classifier.images import grid_size, prepare
from fast_classifier.params import EMBED_DIM, MAX_PATCHES, PATCH
from fast_classifier.positions import Positions

TOL_POS = 1e-5
TOL_PREP = 1e-6
TOL_NET = 1e-4


def synthetic_images(seed: int = 7) -> list[Image.Image]:
    """Deterministic test images of many shapes (gradients + noise + blocks)."""
    rng = np.random.default_rng(seed)
    sizes = [
        (640, 1138),
        (1138, 640),
        (640, 427),
        (500, 500),
        (120, 1500),
        (1500, 120),
        (33, 47),
        (16, 16),
        (3000, 2000),
        (1080, 1920),
        (721, 403),
    ]
    out = []
    for w, h in sizes:
        y, x = np.mgrid[0:h, 0:w]
        a = np.stack([(x * 255 // max(w - 1, 1)), (y * 255 // max(h - 1, 1)), ((x + y) % 256)], -1)
        a = a + rng.integers(-40, 40, size=a.shape)
        a[h // 4 : h // 2, w // 3 : w // 2] = rng.integers(0, 255, size=3)
        out.append(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB"))
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="google/siglip2-base-patch16-naflex")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the ONNX exporter prints emoji

    import onnxruntime as ort
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoImageProcessor, Siglip2VisionModel

    torch.set_grad_enabled(False)
    vm = Siglip2VisionModel.from_pretrained(args.model, dtype=torch.float32).eval()
    proc = AutoImageProcessor.from_pretrained(args.model)
    assert type(proc).__name__ == "Siglip2ImageProcessorPil", type(proc).__name__
    assert vm.config.hidden_size == EMBED_DIM and vm.config.patch_size == PATCH
    side = vm.embeddings.position_embedding_size
    table = vm.embeddings.position_embedding.weight.reshape(side, side, -1).float()

    checks: dict[str, object] = {}
    work = args.out.with_name(args.out.name + ".building")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # --- 1. position matrices, with PyTorch's own kernel ---
    mats = {}
    for n in range(1, MAX_PATCHES + 1):
        x = torch.eye(side).reshape(1, side, 1, side)
        r = F.interpolate(x, size=(1, n), mode="bilinear", align_corners=False, antialias=True)
        mats[n] = r[0, :, 0, :].T.contiguous().numpy()
    np.savez(work / "positions.npz", table=table.numpy(), **{f"A{n}": m for n, m in mats.items()})
    pos = Positions.load(work / "positions.npz")
    worst, grids = 0.0, 0
    for rows in range(1, MAX_PATCHES + 1):
        for cols in range(2, MAX_PATCHES // rows + 1):
            ref = vm.embeddings.resize_positional_embeddings(
                table, torch.tensor([[rows, cols]]), MAX_PATCHES
            )[0]
            worst = max(worst, float(np.abs(ref.numpy() - pos.resized(rows, cols)).max()))
            grids += 1
    ref = vm.embeddings.resize_positional_embeddings(table, torch.tensor([[1, 1]]), MAX_PATCHES)[0]
    worst = max(worst, float(np.abs(ref.numpy() - pos.resized(1, 1)).max()))
    print(f"positions: {grids + 1} grids, max difference {worst:.2e}")
    assert worst <= TOL_POS * max(1.0, float(table.abs().max())), worst
    checks["positions"] = {"grids": grids + 1, "max_abs_diff": worst}

    # --- 2. preparation: numpy vs transformers ---
    imgs = synthetic_images()
    worst = 0.0
    for img in imgs:
        mine = prepare(img)
        hf = proc(images=[img], max_num_patches=MAX_PATCHES, return_tensors="np")
        assert tuple(int(v) for v in hf["spatial_shapes"][0]) == mine[2], (img.size, mine[2])
        assert (hf["pixel_attention_mask"][0] == mine[1]).all()
        assert grid_size(img.height, img.width) == (mine[2][0] * PATCH, mine[2][1] * PATCH)
        worst = max(worst, float(np.abs(hf["pixel_values"][0] - mine[0]).max()))
    print(f"preparation: {len(imgs)} images, max difference {worst:.2e}")
    assert worst <= TOL_PREP, worst
    checks["preparation"] = {"images": len(imgs), "max_abs_diff": worst}

    # --- 3. the export wrapper vs transformers ---
    heads = vm.config.num_attention_heads

    class Core(torch.nn.Module):
        """Image half with positions given from outside (no data-dependent resize)."""

        def __init__(self) -> None:
            super().__init__()
            self.vm = vm

        def forward(
            self, patches: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            h = self.vm.embeddings.patch_embedding(patches) + pos
            neg = (1.0 - mask.to(h.dtype)) * torch.finfo(h.dtype).min
            h = self.vm.encoder(
                inputs_embeds=h, attention_mask=neg[:, None, None, :]
            ).last_hidden_state
            h = self.vm.post_layernorm(h)
            head = self.vm.head
            b, n = h.shape[0], h.shape[1]
            probe = head.probe.expand(b, 1, -1)
            am = neg[:, None, None, :].expand(b, heads, 1, n).reshape(b * heads, 1, n)
            o = head.attention(probe, h, h, attn_mask=am)[0]
            o = o + head.mlp(head.layernorm(o))
            return o[:, 0]

    core = Core().eval()

    def feeds(batch: list[Image.Image]) -> dict[str, np.ndarray]:
        p = [prepare(i) for i in batch]
        return {
            "patches": np.stack([x[0] for x in p]),
            "pos": np.stack([pos.resized(*x[2]) for x in p]),
            "mask": np.stack([x[1] for x in p]),
        }

    worst = 0.0
    for img in imgs:
        hf = proc(images=[img], max_num_patches=MAX_PATCHES, return_tensors="pt")
        ref = vm(**hf).pooler_output
        got = core(*[torch.from_numpy(v) for v in feeds([img]).values()])
        worst = max(worst, float((ref - got).abs().max()))
    print(f"network: max difference vs transformers {worst:.2e}")
    assert worst <= TOL_NET, worst
    checks["network"] = {"max_abs_diff": worst}

    # --- 4. export + ONNX Runtime at several batch sizes ---
    onnx_path = work / "eye.onnx"
    ex = {k: torch.from_numpy(v) for k, v in feeds(imgs[:3]).items()}
    batch = torch.export.Dim("batch", min=1, max=64)
    torch.onnx.export(
        core,
        (ex["patches"], ex["pos"], ex["mask"]),
        str(onnx_path),
        input_names=["patches", "pos", "mask"],
        output_names=["fingerprint"],
        dynamic_shapes={"patches": {0: batch}, "pos": {0: batch}, "mask": {0: batch}},
        dynamo=True,
        external_data=False,
    )
    # the export stores stack traces with this computer's paths: never ship them
    import onnx
    from clean_eye import strip_build_metadata

    model = onnx.load(str(onnx_path))
    print(f"build metadata removed: {strip_build_metadata(model)} entries")
    onnx.save(model, str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    worst = 0.0
    rng = np.random.default_rng(3)
    for bs in (1, 2, 5, 16):
        pick = [imgs[int(i)] for i in rng.integers(0, len(imgs), size=bs)]
        f = feeds(pick)
        o = sess.run(None, f)[0]
        t = core(*[torch.from_numpy(v) for v in f.values()]).numpy()
        worst = max(worst, float(np.abs(o - t).max()))
        assert o.shape == (bs, EMBED_DIM), o.shape
    print(f"ONNX Runtime vs PyTorch, batches 1/2/5/16: max difference {worst:.2e}")
    assert worst <= TOL_NET, worst
    checks["onnx_runtime"] = {"batches": [1, 2, 5, 16], "max_abs_diff": worst}

    # --- 5. manifest ---
    manifest = {
        "name": "siglip2-base-patch16-naflex-image",
        "format": 1,
        "source": args.model,
        "license": "Apache-2.0 (weights by Google; this file is a conversion)",
        "embed_dim": EMBED_DIM,
        "max_patches": MAX_PATCHES,
        "files": {
            n: {"sha256": sha256(work / n), "size": (work / n).stat().st_size}
            for n in ("eye.onnx", "positions.npz")
        },
        "checks": checks,
        "built_with": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    if args.out.exists():
        shutil.rmtree(args.out)
    work.rename(args.out)
    print(f"eye written to {args.out} (eye_id {manifest['files']['eye.onnx']['sha256'][:12]}...)")


if __name__ == "__main__":
    main()
