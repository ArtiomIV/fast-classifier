from __future__ import annotations

import json
from pathlib import Path

import pytest

from fast_classifier import cli
from fast_classifier import task as T

from .conftest import COLORS, FakeEye, colored


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A CSV of 25 examples per colour, 3 images each, written as PNG at run time."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = ["id,class,images,group"]
    for name, rgb in COLORS.items():
        for i in range(25):
            paths = []
            for k in range(3):
                p = img_dir / f"{name}-{i}-{k}.png"
                colored(rgb, seed=1000 * i + k + len(name)).save(p)
                paths.append(f"imgs/{p.name}")
            rows.append(f"{name}-{i},{name},{'|'.join(paths)},g{i % 2}")
    csv = tmp_path / "examples.csv"
    csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return csv


@pytest.fixture(autouse=True)
def fake_eye(monkeypatch: pytest.MonkeyPatch) -> None:
    eye = FakeEye()
    monkeypatch.setattr(cli, "_eye", lambda args: eye)
    original = T.Task.eye

    def eye_or_fake(self: T.Task) -> FakeEye:
        if self._eye_obj is None:
            self._eye_obj = eye
        return original(self)  # type: ignore[return-value]

    monkeypatch.setattr(T.Task, "eye", eye_or_fake)


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_full_flow(tmp_path: Path, dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    task = str(tmp_path / "colors")
    assert (
        run(capsys, "new", task, "--classes", "red,green,blue", "--images-per-example", "3")[0] == 0
    )
    code, out, _ = run(capsys, "add", task, "--csv", str(dataset))
    assert code == 0 and "added" in out
    code, out, _ = run(capsys, "--json", "counts", task)
    assert json.loads(out)["red"]["total"] == 25
    code, out, _ = run(capsys, "train", task)
    assert code == 0 and "judge v001 trained" in out and "if your app used a threshold" in out
    assert "Out-of-fold report" in out and "Out-of-fold mistakes" in out
    img = tmp_path / "imgs" / "green-3-0.png"
    code, out, _ = run(capsys, "--json", "classify", task, str(img), "--id", "x1")
    probs = json.loads(out)
    assert max(probs, key=lambda c: probs[c]) == "green"
    code, out, _ = run(
        capsys, "confirm", task, "x1", "red", "--images", str(img), str(img), str(img)
    )
    assert code == 0 and "correction" in out
    code, out, _ = run(capsys, "--json", "status", task)
    assert json.loads(out)["active"] == "v001"
    assert run(capsys, "improve", task, "--force")[0] == 0
    code, out, _ = run(capsys, "versions", task)
    assert "v001" in out and "v002" in out
    assert run(capsys, "activate", task, "v001")[0] == 0
    code, out, _ = run(capsys, "report", task)
    assert code == 0 and "Judge v001" in out and "Out-of-fold report" in out


def test_errors_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys, "counts", str(tmp_path / "missing"))
    assert code == 2 and "no task" in err
