from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from fast_classifier import task as T
from fast_classifier.errors import DatasetError, EyeError, NotTrainedError, TaskError
from fast_classifier.task import Example, Task

from .conftest import COLORS, FakeEye, colored


def examples(n_per: int, start: int = 0, prefix: str = "ex") -> list[Example]:
    out = []
    for name, rgb in COLORS.items():
        for i in range(start, start + n_per):
            imgs = [colored(rgb, seed=hash((name, i, k)) % 10_000) for k in range(3)]
            out.append(Example(f"{prefix}-{name}-{i}", imgs, name, group=f"g{i % 3}"))
    return out


@pytest.fixture
def task(tmp_path: Path, fake_eye: FakeEye) -> Task:
    t = Task.create(tmp_path / "colors", list(COLORS), 3, fake_eye)
    t.add(examples(25))
    return t


def test_create_rules(tmp_path: Path, fake_eye: FakeEye) -> None:
    with pytest.raises(TaskError):
        Task.create(tmp_path / "x", ["only"], 3, fake_eye)
    with pytest.raises(TaskError):
        Task.create(tmp_path / "y", ["a", "a"], 3, fake_eye)
    with pytest.raises(ValueError):
        Task.create(tmp_path / "z", ["a", "../b"], 3, fake_eye)
    t = Task.create(
        tmp_path / "ok", ["combattimento", "verità", ("altro", "everything else")], 2, fake_eye
    )
    assert t.classes == ["combattimento", "verità", "altro"]
    with pytest.raises(TaskError, match="not empty"):
        Task.create(tmp_path / "ok", ["a", "b"], 2, fake_eye)


def test_open_checks_the_eye(task: Task) -> None:
    assert Task.open(task.folder, FakeEye()).classes == list(COLORS)
    with pytest.raises(EyeError):
        Task.open(task.folder, FakeEye("another-eye"))


def test_add_validates(task: Task) -> None:
    too_many = Example("z", [colored((1, 2, 3), k) for k in range(4)], "red")
    with pytest.raises(DatasetError, match="1 to 3"):
        task.add([too_many])
    with pytest.raises(DatasetError, match="1 to 3"):
        task.add([Example("z", [], "red")])
    short = Example("short", [colored(COLORS["red"], 1)], "red")  # a very short video: 1 frame
    assert task.add([short]) == {"added": 1, "fewer_images": 1}
    with pytest.raises(DatasetError, match="unknown class"):
        task.add([Example("z", [colored((1, 2, 3), k) for k in range(3)], "purple")])


def test_parts_do_not_depend_on_input_order(tmp_path: Path, fake_eye: FakeEye) -> None:
    exs = examples(25)
    a = Task.create(tmp_path / "a", list(COLORS), 3, fake_eye)
    b = Task.create(tmp_path / "b", list(COLORS), 3, fake_eye)
    a.add(exs)
    b.add(list(reversed(exs)))
    assert {r.id: r.part for r in a.store.rows()} == {r.id: r.part for r in b.store.rows()}


def test_too_few_examples_refuses_training(tmp_path: Path, fake_eye: FakeEye) -> None:
    t = Task.create(tmp_path / "few", list(COLORS), 3, fake_eye)
    t.add(examples(10))
    with pytest.raises(DatasetError, match="minimum"):
        t.train()


def test_train_classify_confirm(task: Task) -> None:
    with pytest.raises(NotTrainedError):
        task.classify([colored(COLORS["red"], 1)])
    r = task.train()
    assert r["version"] == "v001" and task.active_version() == "v001"
    assert r["test_metrics"]["balanced_accuracy"] > 0.9
    assert (task.folder / "judges" / "v001.npz").is_file()
    with pytest.raises(TaskError, match="improve"):
        task.train()

    p = task.classify([colored(COLORS["green"], 99 + k) for k in range(3)], id="new-1")
    assert set(p) == set(COLORS) and abs(sum(p.values()) - 1) < 1e-9
    assert max(p, key=lambda c: p[c]) == "green"
    assert task.classify([colored(COLORS["blue"], 5)])  # any number of images is fine to classify
    assert task.store.pending_count() == 1

    assert task.confirm("new-1", "blue") == {"result": "added", "kind": "correction"}
    task.classify([colored(COLORS["red"], 300 + k) for k in range(3)], id="new-2")
    assert task.confirm("new-2", "red")["kind"] == "explicit"
    task.classify([colored(COLORS["red"], 400 + k) for k in range(3)], id="new-3")
    assert task.confirm("new-3", "red", kind="implicit")["kind"] == "implicit"
    with pytest.raises(TaskError, match="pending"):
        task.confirm("never-seen", "red")
    assert (
        task.confirm("never-seen", "red", images=[colored(COLORS["red"], k) for k in range(3)])[
            "result"
        ]
        == "added"
    )
    with pytest.raises(DatasetError):
        task.confirm("x", "purple")


def test_silence_is_not_an_example(task: Task) -> None:
    task.train()
    before = task.store.total()
    task.classify([colored(COLORS["red"], k) for k in range(3)], id="silent")
    assert task.store.total() == before  # only a confirmation creates an example


def test_ready_counts_since_the_last_attempt(task: Task) -> None:
    task.train()
    s = task.status()
    assert s["new_since_last_attempt"] == 0 and s["needed"] == 50 and not s["ready"]
    assert task.improve()["outcome"] == "not_ready"
    task.add(examples(17, start=100, prefix="more"))  # 51 new examples
    assert task.ready()
    out = task.improve()
    assert out["outcome"] in {"promoted", "discarded"} and out["version"] == "v002"
    assert not task.ready()  # a discarded candidate does not retrigger


def test_tie_keeps_the_old_judge(task: Task) -> None:
    task.train()
    out = task.improve(force=True)  # same data -> same judge -> tie
    assert out["outcome"] == "discarded" and task.active_version() == "v001"
    assert [v["version"] for v in task.versions()] == ["v001", "v002"]


def test_promotion_switches_and_rollback(task: Task, monkeypatch: pytest.MonkeyPatch) -> None:
    task.train()
    monkeypatch.setattr(T, "promotion", lambda old, new: (True, "forced for the test"))
    out = task.improve(force=True)
    assert out["outcome"] == "promoted" and task.active_version() == "v002"
    assert task.judge().version == "v002"
    task.activate("v001")
    assert task.active_version() == "v001" and task.judge().version == "v001"
    assert Task.open(task.folder, FakeEye()).judge().version == "v001"


def test_report_and_log(task: Task) -> None:
    events: list[dict] = []
    t = Task.open(task.folder, FakeEye(), on_event=events.append)
    t.train()
    rep = t.report()
    assert rep["version"] == "v001" and rep["n"] > 0
    lines = [
        json.loads(x) for x in (t.folder / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [x["event"] for x in lines][:3] == ["created", "examples_added", "trained"]
    assert events and events[-1]["event"] == "trained"


def test_a_failing_callback_never_breaks_the_tool(task: Task) -> None:
    def boom(_: dict) -> None:
        raise RuntimeError("app bug")

    t = Task.open(task.folder, FakeEye(), on_event=boom)
    t.train()  # must not raise


def test_classify_while_improving(task: Task, monkeypatch: pytest.MonkeyPatch) -> None:
    task.train()
    monkeypatch.setattr(T, "promotion", lambda old, new: (True, "forced"))
    errors: list[BaseException] = []
    stop = threading.Event()

    def classify_loop() -> None:
        i = 0
        try:
            while not stop.is_set():
                p = task.classify([colored(COLORS["red"], i)], id=f"c{i}")
                assert abs(sum(p.values()) - 1) < 1e-9
                i += 1
        except BaseException as e:
            errors.append(e)

    th = threading.Thread(target=classify_loop)
    th.start()
    for _ in range(3):
        task.improve(force=True)
    stop.set()
    th.join()
    assert not errors and task.active_version() == "v004"


def test_sources_are_recorded_with_sha256(tmp_path: Path, fake_eye: FakeEye) -> None:
    t = Task.create(tmp_path / "src", list(COLORS), 2, fake_eye)
    paths = []
    for k in range(2):
        p = tmp_path / f"img{k}.png"
        colored(COLORS["red"], k).save(p)
        paths.append(p)
    t.add([Example("one", paths, "red")])
    import sqlite3

    con = sqlite3.connect(t.store.path)
    (raw,) = con.execute("SELECT sources FROM examples WHERE id = 'one'").fetchone()
    con.close()
    src = json.loads(raw)
    assert [s["path"] for s in src] == [str(p.resolve()) for p in paths]
    assert all(len(s["sha256"]) == 64 for s in src)


def test_a_failed_confirm_keeps_the_pending_prediction(task: Task) -> None:
    task.train()
    task.classify([colored(COLORS["red"], 1)], id="one-frame")  # 1 image: allowed
    with pytest.raises(DatasetError):
        task.confirm("one-frame", "red", images=[colored(COLORS["red"], k) for k in range(5)])
    assert task.store.get_pending("one-frame") is not None  # not lost
    assert task.confirm("one-frame", "red")["result"] == "added"
    assert task.store.get_pending("one-frame") is None


def test_the_judge_learns_from_train_and_val_never_test(task: Task) -> None:
    task.train()
    meta = json.loads((task.folder / "judges" / "v001.json").read_text(encoding="utf-8"))
    counts = task.counts()
    pool = sum(c["train"] + c["val"] for c in counts.values())
    assert meta["data"]["examples"] == {
        "learned_from": pool,
        "test": sum(c["test"] for c in counts.values()),
    }
    assert meta["selection"]["method"] == "cross-validation" and meta["selection"]["folds"] == 5


def test_the_out_of_fold_report_is_saved_with_the_judge(task: Task) -> None:
    r = task.train()
    oof = r["out_of_fold"]
    counts = task.counts()
    assert oof["n"] == sum(c["train"] + c["val"] for c in counts.values())  # the whole pool
    assert oof["fold_mode"].endswith("stratified by class")  # 3 groups < 5
    assert set(oof["per_group"]) == {"g0", "g1", "g2"}
    assert sum(g["n"] for g in oof["per_group"].values()) == oof["n"]
    assert all({"id", "label", "answer", "confidence"} <= set(m) for m in oof["mistakes"])
    assert task.report()["out_of_fold"]["n"] == oof["n"]
