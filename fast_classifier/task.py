"""A task: the user's classes, examples, judges and self-improvement loop, in one folder.

    <task>/
      task.json        classes (with descriptions), images per example, eye id, parameter version
      examples.sqlite  examples (fingerprints + labels + part + kind) and pending predictions
      judges/vNNN.npz  weights, biases, T        judges/vNNN.json  metrics, data used, outcome
      active.json      the judge in use
      log.jsonl        every decision, one JSON line, append-only

The tool answers with probabilities only. It never applies a threshold.
"""

from __future__ import annotations

import contextlib
import csv
import json
import random
import re
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from . import params as P
from ._files import read_json, safe_name, sha256_file, write_json
from .errors import DatasetError, EyeError, NotTrainedError, TaskError
from .images import ImageInput
from .judge import Judge, example_probs, fit_cv, make_folds
from .metrics import evaluate, mistakes, promotion
from .store import Row, Store, now

TASK_FILE, DB, JUDGES, ACTIVE, LOG = (
    "task.json",
    "examples.sqlite",
    "judges",
    "active.json",
    "log.jsonl",
)
_ID = re.compile(r"^[^\x00-\x1f\x7f]{1,200}$")


class EyeLike(Protocol):
    """What a task needs from an eye (the real one, or a test double)."""

    id: str

    def embed(self, images: Sequence[ImageInput]) -> NDArray[np.float32]: ...


@dataclass
class Example:
    id: str
    images: Sequence[ImageInput]
    label: str
    group: str | None = None
    sources: list[dict[str, str]] | None = field(default=None, repr=False)


def _sources(images: Sequence[ImageInput]) -> list[dict[str, str]] | None:
    """Where the images come from (absolute path + SHA-256), for file inputs only.

    Only needed to rebuild fingerprints if the eye were ever replaced. Absolute
    paths reveal local folder names: strip them before sharing a task folder.
    """
    out = [
        {"path": str(Path(s).resolve()), "sha256": sha256_file(Path(s))}
        for s in images
        if isinstance(s, str | Path)
    ]
    return out or None


class Task:
    def __init__(
        self,
        folder: Path,
        config: dict[str, Any],
        eye: EyeLike | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.folder = folder
        self.config = config
        self.on_event = on_event
        self._eye_obj = eye
        self._lock = threading.RLock()
        self._improve_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self.store = Store(folder / DB)
        self._judge: Judge | None = None
        if eye is not None and eye.id != self.eye_id:
            raise EyeError("this eye is not the one the task was created with (eye id mismatch)")

    # ------------------------------------------------------------ create / open
    @classmethod
    def create(
        cls,
        folder: Path,
        classes: Sequence[str | tuple[str, str]],
        images_per_example: int,
        eye: EyeLike,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> Task:
        folder = Path(folder)
        if folder.exists() and any(folder.iterdir()):
            raise TaskError(f"{folder} exists and is not empty")
        names, described = [], []
        for c in classes:
            name, desc = (c, "") if isinstance(c, str) else c
            names.append(safe_name(name, "class name"))
            described.append({"name": name, "description": desc})
        if len(names) < 2 or len(set(names)) != len(names):
            raise TaskError("a task needs at least 2 distinct classes")
        if not 1 <= images_per_example <= 64:
            raise TaskError("images per example must be between 1 and 64")
        folder.mkdir(parents=True, exist_ok=True)
        config = {
            "format": 1,
            "classes": described,
            "images_per_example": images_per_example,
            "eye_id": eye.id,
            "params_version": P.PARAMS_VERSION,
            "created_at": now(),
        }
        write_json(folder / TASK_FILE, config)
        task = cls(folder, config, eye, on_event)
        task._log({"event": "created", "classes": names, "images_per_example": images_per_example})
        return task

    @classmethod
    def open(
        cls,
        folder: Path,
        eye: EyeLike | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> Task:
        folder = Path(folder)
        if not (folder / TASK_FILE).is_file():
            raise TaskError(f"no task at {folder}")
        config = read_json(folder / TASK_FILE)
        if config.get("format") != 1 or config.get("params_version") != P.PARAMS_VERSION:
            raise TaskError(f"task {folder} was made with another version of the method")
        return cls(folder, config, eye, on_event)

    @property
    def classes(self) -> list[str]:
        return [c["name"] for c in self.config["classes"]]

    @property
    def images_per_example(self) -> int:
        return int(self.config["images_per_example"])

    @property
    def eye_id(self) -> str:
        return str(self.config["eye_id"])

    def eye(self) -> EyeLike:
        if self._eye_obj is None:
            from .eye import Eye

            eye = Eye.open()
            if eye.id != self.eye_id:
                raise EyeError("the installed eye is not the one this task was created with")
            self._eye_obj = eye
        return self._eye_obj

    # ------------------------------------------------------------ examples
    def _check_label(self, label: str) -> None:
        if label not in self.classes:
            raise DatasetError(f"unknown class {label!r}; this task has {self.classes}")

    def add(
        self, examples: Iterable[Example], progress: Callable[[int, int], None] | None = None
    ) -> dict[str, int]:
        """Add labelled examples (the initial dataset, or more of it). Order does not matter:
        examples are shuffled with the fixed seed before parts are assigned.

        An example has 1 to ``images_per_example`` images (a very short video may
        give fewer frames); the result counts the short ones as ``fewer_images``."""
        items = list(examples)
        seen = set()
        short = 0
        for ex in items:
            if not isinstance(ex.id, str) or not _ID.match(ex.id) or ex.id in seen:
                raise DatasetError(f"bad or duplicate example id {ex.id!r}")
            seen.add(ex.id)
            self._check_label(ex.label)
            self._check_count(ex.id, len(ex.images))
            short += len(ex.images) < self.images_per_example
        items.sort(key=lambda e: e.id)
        random.Random(P.SPLIT_SEED).shuffle(items)  # noqa: S311 - a repeatable shuffle, not security
        out: dict[str, int] = {}
        eye = self.eye()
        for i, ex in enumerate(items):
            emb = eye.embed(ex.images)
            sources = ex.sources or _sources(ex.images)
            st = self.store.upsert(ex.id, ex.label, "initial", emb, eye.id, ex.group, sources)
            out[st] = out.get(st, 0) + 1
            if progress:
                progress(i + 1, len(items))
        if short:
            out["fewer_images"] = short
        self._log({"event": "examples_added", "n": len(items), "result": out})
        return out

    def _check_count(self, id_: str, n: int) -> None:
        if not 1 <= n <= self.images_per_example:
            raise DatasetError(
                f"example {id_!r} has {n} images: the task takes 1 to {self.images_per_example}"
            )

    def add_csv(
        self, csv_path: Path, progress: Callable[[int, int], None] | None = None
    ) -> dict[str, int]:
        """CSV with columns id, class, images (paths separated by '|', relative to the CSV), optional group."""
        csv_path = Path(csv_path)
        base = csv_path.parent
        items = []
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            need = {"id", "class", "images"}
            if not reader.fieldnames or not need <= set(reader.fieldnames):
                raise DatasetError(f"{csv_path} needs columns {sorted(need)} (+ optional group)")
            for row in reader:
                paths = [base / p.strip() for p in row["images"].split("|") if p.strip()]
                items.append(Example(row["id"], paths, row["class"], (row.get("group") or None)))
        return self.add(items, progress)

    def counts(self) -> dict[str, dict[str, int]]:
        c = self.store.counts()
        return {
            name: c.get(name, {"train": 0, "val": 0, "test": 0, "total": 0, "implicit": 0})
            for name in self.classes
        }

    def check_dataset(self) -> tuple[list[str], list[str]]:
        errors, warnings = [], []
        for name, c in self.counts().items():
            if c["total"] < P.MIN_PER_CLASS:
                errors.append(
                    f"class {name!r} has {c['total']} examples, the minimum is {P.MIN_PER_CLASS}"
                )
            elif c["total"] < P.WARN_PER_CLASS:
                warnings.append(
                    f"class {name!r} has only {c['total']} examples: {P.WARN_PER_CLASS}+ is advisable"
                )
            if c["test"] < P.PROMOTE_MIN_CLASS_TEST:
                warnings.append(
                    f"class {name!r} has {c['test']} test examples: too few to be guarded by the promotion rule"
                )
        return errors, warnings

    def _data(
        self, parts: tuple[str, ...], max_seq: int | None
    ) -> tuple[list[Row], list[tuple[NDArray[np.float32], int]]]:
        idx = {c: i for i, c in enumerate(self.classes)}
        rows = self.store.rows(parts, max_seq)
        return rows, [(r.emb, idx[r.label]) for r in rows]

    # ------------------------------------------------------------ judges
    @property
    def judges_dir(self) -> Path:
        return self.folder / JUDGES

    def versions(self) -> list[dict[str, Any]]:
        active = self.active_version()
        out = []
        for p in sorted(self.judges_dir.glob("v*.json")):
            m = json.loads(p.read_text(encoding="utf-8"))
            t = m.get("test_metrics", {})
            out.append(
                {
                    "version": p.stem,
                    "created_at": m.get("created_at"),
                    "outcome": m.get("outcome"),
                    "reason": m.get("reason"),
                    "test_balanced_accuracy": t.get("balanced_accuracy"),
                    "test_n": t.get("n"),
                    "active": p.stem == active,
                }
            )
        return out

    def _next_version(self) -> str:
        nums = [int(p.stem[1:]) for p in self.judges_dir.glob("v*.json") if p.stem[1:].isdigit()]
        return f"v{max(nums, default=0) + 1:03d}"

    def active_version(self) -> str | None:
        p = self.folder / ACTIVE
        return str(read_json(p)["version"]) if p.is_file() else None

    def _load(self, version: str) -> Judge:
        j = Judge.load(self.judges_dir, version)
        if j.eye_id != self.eye_id or j.classes != self.classes:
            raise TaskError(f"judge {version} belongs to another eye or another set of classes")
        return j

    def judge(self) -> Judge:
        with self._lock:
            if self._judge is None:
                v = self.active_version()
                if v is None:
                    raise NotTrainedError("this task has no judge yet: train it first")
                self._judge = self._load(v)
            return self._judge

    def _set_active(self, judge: Judge) -> None:
        with self._lock:
            write_json(self.folder / ACTIVE, {"version": judge.version, "since": now()})
            self._judge = judge

    def _evaluate(
        self, judge: Judge, rows: list[Row], data: list[tuple[NDArray[np.float32], int]]
    ) -> dict[str, Any]:
        if not data:
            return {"n": 0}
        probs = example_probs(judge.W, judge.b, judge.T, data)
        return evaluate(probs, [c for _, c in data], self.classes, [r.group for r in rows])

    def _fit_candidate(
        self, snapshot: int, version: str
    ) -> tuple[Judge, list[Row], list[tuple[NDArray[np.float32], int]]]:
        errors, warnings = self.check_dataset()
        if errors:
            raise DatasetError("; ".join(errors))
        # learning pool = train + val; the knobs are chosen by cross-validation on it,
        # then the judge learns from all of it. The test part is never learned from.
        pool_rows, pool_d = self._data(("train", "val"), snapshot)
        test_rows, test_d = self._data(("test",), snapshot)
        folds, how = make_folds(
            [r.id for r in pool_rows], [c for _, c in pool_d], [r.group for r in pool_rows]
        )
        scored = [r.kind != "implicit" for r in pool_rows]  # implicit = the old judge's answers
        W, b, T, selection, oof = fit_cv(pool_d, scored, folds, len(self.classes))
        selection["fold_mode"] = how
        # the out-of-fold answers: each from a judge that never saw the example (nor
        # its group, with groups). Only examples labelled by a person are scored.
        keep = [i for i, ok in enumerate(scored) if ok]
        labels = [pool_d[i][1] for i in keep]
        ids = [pool_rows[i].id for i in keep]
        groups = [pool_rows[i].group for i in keep]
        out_of_fold = {
            "fold_mode": how,
            **evaluate(oof[keep], labels, self.classes, groups),
            "mistakes": mistakes(oof[keep], labels, self.classes, ids, groups),
        }
        counts = {"learned_from": len(pool_d), "test": len(test_d)}
        meta = {
            "version": version,
            "created_at": now(),
            "l2": selection["l2"],
            "selection": selection,
            "out_of_fold": out_of_fold,
            "data": {"seq": snapshot, "examples": counts},
            "params": P.as_dict(),
            "warnings": warnings,
        }
        return Judge(self.classes, W, b, T, self.eye_id, meta), test_rows, test_d

    def train(self) -> dict[str, Any]:
        """First training. Later trainings go through improve()."""
        with self._improve_lock:
            if self.active_version() is not None:
                raise TaskError("this task already has a judge: use improve()")
            snapshot = self.store.max_seq()
            version = self._next_version()
            cand, test_rows, test_d = self._fit_candidate(snapshot, version)
            m = self._evaluate(cand, test_rows, test_d)
            cand.meta.update({"outcome": "initial", "test_metrics": m})
            cand.save(self.judges_dir)
            self._set_active(cand)
            self.store.set_meta("last_attempt_seq", str(snapshot))
            summary = {
                "event": "trained",
                "version": version,
                "T": cand.T,
                "l2": cand.meta["l2"],
                "test_balanced_accuracy": m.get("balanced_accuracy"),
                "out_of_fold_balanced_accuracy": cand.meta["out_of_fold"].get("balanced_accuracy"),
                "warnings": cand.meta["warnings"],
            }
            self._log(summary)
            return {**summary, "test_metrics": m, "out_of_fold": cand.meta["out_of_fold"]}

    # ------------------------------------------------------------ use
    def classify(self, images: Sequence[ImageInput], id: str | None = None) -> dict[str, float]:
        """Images of ONE item -> its probabilities over the classes. With ``id``, the
        fingerprints wait (PENDING_DAYS) for a confirmation; nothing waits for it."""
        judge = self.judge()
        eye = self.eye()
        emb = eye.embed(images)
        p = judge.probs(emb)
        if id is not None:
            if not _ID.match(id):
                raise TaskError(f"bad id {id!r}")
            best = int(p.argmax())
            self.store.put_pending(
                id, emb, eye.id, judge.version, self.classes[best], float(p[best])
            )
        return {c: float(v) for c, v in zip(self.classes, p, strict=True)}

    def confirm(
        self,
        id: str,
        label: str,
        kind: str = "explicit",
        images: Sequence[ImageInput] | None = None,
        group: str | None = None,
    ) -> dict[str, str]:
        """A person confirmed (explicit) or left unchanged (implicit) the class of an item.

        An explicit confirmation with a class different from the judge's answer is a
        correction. Without a pending prediction for ``id``, pass ``images``.
        """
        self._check_label(label)
        if kind not in ("explicit", "implicit"):
            raise TaskError("kind must be 'explicit' or 'implicit'")
        pend = self.store.get_pending(id)  # deleted only once the example is stored
        if pend is not None and pend.eye_id != self.eye_id:
            pend = None
        judge_info: tuple[str | None, str | None, float | None] = (None, None, None)
        if pend is not None:
            judge_info = (pend.judge_version, pend.answer, pend.conf)
            if kind == "explicit" and pend.answer is not None and pend.answer != label:
                kind = "correction"
        if images is not None:  # the images given now are the example
            emb = self.eye().embed(images)
        elif pend is not None:
            emb = pend.emb
        else:
            raise TaskError(f"no pending prediction for {id!r}: pass the images")
        self._check_count(id, emb.shape[0])
        sources = _sources(images) if images else None
        status = self.store.upsert(id, label, kind, emb, self.eye_id, group, sources, judge_info)
        self.store.delete_pending(id)
        self.store.purge_pending()
        self._log({"event": "confirmed", "id": id, "label": label, "kind": kind, "result": status})
        return {"result": status, "kind": kind}

    # ------------------------------------------------------------ self-improvement
    def status(self) -> dict[str, Any]:
        last = int(self.store.get_meta("last_attempt_seq", "0") or 0)
        new = self.store.changed_since(last)
        total = self.store.total()
        need = max(P.RETRAIN_MIN_NEW, int(np.ceil(P.RETRAIN_MIN_FRACTION * max(total - new, 0))))
        return {
            "active": self.active_version(),
            "examples": total,
            "new_since_last_attempt": new,
            "needed": need,
            "ready": self.active_version() is not None and new >= need,
            "pending": self.store.pending_count(),
            "counts": self.counts(),
        }

    def ready(self) -> bool:
        return bool(self.status()["ready"])

    def improve(self, force: bool = False) -> dict[str, Any]:
        """Retrain on old + new examples; keep the new judge only if it is better on a
        test set neither judge has seen. Without a judge yet, this is the first training."""
        if self.active_version() is None:
            return self.train()
        with self._improve_lock:
            st = self.status()
            if not st["ready"] and not force:
                return {
                    "event": "improve",
                    "outcome": "not_ready",
                    **{k: st[k] for k in ("new_since_last_attempt", "needed")},
                }
            snapshot = self.store.max_seq()
            old = self.judge()
            version = self._next_version()
            cand, test_rows, test_d = self._fit_candidate(snapshot, version)
            old_m = self._evaluate(old, test_rows, test_d)
            new_m = self._evaluate(cand, test_rows, test_d)
            ok, reason = promotion(old_m, new_m)
            cand.meta.update(
                {
                    "outcome": "promoted" if ok else "discarded",
                    "reason": reason,
                    "compared_with": old.version,
                    "test_metrics": new_m,
                    "old_test_metrics": old_m,
                }
            )
            cand.save(self.judges_dir)
            if ok:
                self._set_active(cand)
            self.store.set_meta("last_attempt_seq", str(snapshot))
            summary = {
                "event": "improve",
                "outcome": cand.meta["outcome"],
                "version": version,
                "reason": reason,
                "old": old.version,
                "old_test_balanced_accuracy": old_m.get("balanced_accuracy"),
                "new_test_balanced_accuracy": new_m.get("balanced_accuracy"),
                "test_n": new_m.get("n"),
            }
            self._log(summary)
            return summary

    def activate(self, version: str) -> None:
        """Make an existing version the active judge (e.g. to roll back)."""
        j = self._load(version)
        self._set_active(j)
        self._log({"event": "activated", "version": version})

    def report(self, version: str | None = None) -> dict[str, Any]:
        """Metrics of a judge (default: the active one) on today's test set, plus the
        out-of-fold report saved when it was trained."""
        j = self._load(version) if version else self.judge()
        rows, data = self._data(("test",), None)
        return {
            "version": j.version,
            "T": j.T,
            **self._evaluate(j, rows, data),
            "out_of_fold": j.meta.get("out_of_fold", {}),
        }

    # ------------------------------------------------------------ log
    def _log(self, event: dict[str, Any]) -> None:
        line = {"at": now(), **event}
        with self._log_lock, (self.folder / LOG).open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        if self.on_event:
            with contextlib.suppress(Exception):  # the app's callback must never break the tool
                self.on_event(line)


__all__ = ["Example", "EyeLike", "Task"]
