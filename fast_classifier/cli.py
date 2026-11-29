"""Command line: fast-classifier <command> ...  (add --json for machine-readable output)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .errors import FastClassifierError
from .eye import (
    Eye,
    default_eye_dir,
    download,
    download_official,
    eye_id_of,
    install_from,
    verify,
)
from .metrics import format_mistakes, format_report
from .task import Task

MISTAKES_SHOWN = 25  # lines of the mistakes list in the text output (--json has all)


def _out(args: argparse.Namespace, obj: Any, text: str | None = None) -> None:
    if args.json or text is None:
        print(json.dumps(obj, ensure_ascii=False, indent=1))
    else:
        print(text)


def _eye(args: argparse.Namespace) -> Eye:
    return Eye.open(
        Path(args.eye) if args.eye else None,
        args.threads,
        cache=not args.no_cache,
        progress=_DownloadProgress(),
    )


def _progress(done: int, total: int) -> None:
    if done == total or done % 25 == 0:
        print(f"  {done}/{total} examples", file=sys.stderr)


class _DownloadProgress:
    """Prints a download's progress to stderr, one line every 10 %."""

    def __init__(self) -> None:
        self.shown: dict[str, int] = {}

    def __call__(self, name: str, done: int, total: int) -> None:
        if not total:
            return
        step = min(10, done * 10 // total)
        if step > self.shown.get(name, -1):
            self.shown[name] = step
            print(f"  {name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", file=sys.stderr)


def cmd_eye(args: argparse.Namespace) -> None:
    dest = Path(args.dest) if args.dest else default_eye_dir()
    if args.action == "install":
        if not args.source:
            raise ValueError("eye install needs the folder to install from")
        path = install_from(Path(args.source), dest)
    elif args.action == "download":
        if args.source:
            path = download(args.source, dest, progress=_DownloadProgress())
        else:
            print(f"downloading the official eye to {dest} ...", file=sys.stderr)
            path = download_official(dest, _DownloadProgress())
    else:
        path = dest
        verify(dest, force=True)
    eye_id = eye_id_of(verify(path))
    _out(args, {"eye": str(path), "eye_id": eye_id}, f"eye OK at {path} (id {eye_id[:12]}...)")


def cmd_new(args: argparse.Namespace) -> None:
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    t = Task.create(Path(args.task), classes, args.images_per_example, _eye(args))
    _out(
        args,
        {"task": str(t.folder), "classes": t.classes},
        f"task created at {t.folder}: {', '.join(t.classes)}",
    )


def _counts_text(t: Task) -> str:
    lines = [f"{'class':<24} {'total':>6} {'train':>6} {'val':>6} {'test':>6} {'implicit':>9}"]
    for name, c in t.counts().items():
        lines.append(
            f"{name:<24} {c['total']:>6} {c['train']:>6} {c['val']:>6} {c['test']:>6} {c['implicit']:>9}"
        )
    errors, warnings = t.check_dataset()
    lines += [f"ERROR: {e}" for e in errors] + [f"warning: {w}" for w in warnings]
    return "\n".join(lines)


def cmd_add(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task), _eye(args))
    res = t.add_csv(Path(args.csv), _progress)
    _out(args, {"result": res, "counts": t.counts()}, f"added: {res}\n{_counts_text(t)}")


def cmd_counts(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task))
    _out(args, t.counts(), _counts_text(t))


def cmd_train(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task))
    r = t.train()
    text = (
        f"judge {r['version']} trained (L2 {r['l2']}, T {r['T']})\n"
        + "\n".join(f"warning: {w}" for w in r["warnings"])
        + "\n"
        + format_report(r["test_metrics"])
        + "\n\n"
        + _out_of_fold_text(r["out_of_fold"])
    )
    _out(args, r, text)


def _out_of_fold_text(oof: dict[str, Any]) -> str:
    if not oof.get("n"):
        return "No out-of-fold report (judge trained before method version 3)."
    title = (
        f"Out-of-fold report ({oof['fold_mode']}): "
        "every answer from a judge that never saw the example"
    )
    return format_report(oof, title) + "\n\n" + format_mistakes(oof["mistakes"], MISTAKES_SHOWN)


def cmd_report(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task))
    r = t.report(args.version)
    text = format_report(r, f"Judge {r['version']} (T {r['T']}) on the test set")
    _out(args, r, text + "\n\n" + _out_of_fold_text(r["out_of_fold"]))


def cmd_classify(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task), _eye(args))
    p = t.classify(args.images, id=args.id)
    _out(
        args, p, "\n".join(f"{c:<24} {v:6.1%}" for c, v in sorted(p.items(), key=lambda kv: -kv[1]))
    )


def cmd_confirm(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task), _eye(args) if args.images else None)
    r = t.confirm(
        args.id,
        args.label,
        "implicit" if args.implicit else "explicit",
        args.images or None,
        args.group,
    )
    _out(args, r, f"{args.id}: {r['kind']} -> {r['result']}")


def cmd_improve(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task))
    r = t.improve(force=args.force)
    _out(args, r, json.dumps(r, ensure_ascii=False, indent=1))


def cmd_status(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task))
    s = t.status()
    _out(
        args,
        s,
        f"active judge {s['active']}, {s['examples']} examples, {s['new_since_last_attempt']} new "
        f"(retrain at {s['needed']}): ready {s['ready']}, {s['pending']} pending\n{_counts_text(t)}",
    )


def cmd_versions(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task))
    v = t.versions()
    lines = [
        f"{'*' if x['active'] else ' '} {x['version']}  {x['outcome']:<10} {x['created_at']}  "
        f"test {x['test_balanced_accuracy'] if x['test_balanced_accuracy'] is None else format(x['test_balanced_accuracy'], '.1%')}"
        f"  {x['reason'] or ''}"
        for x in v
    ]
    _out(args, v, "\n".join(lines) or "no judges yet")


def cmd_activate(args: argparse.Namespace) -> None:
    t = Task.open(Path(args.task))
    t.activate(args.version)
    _out(args, {"active": args.version}, f"active judge: {args.version}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fast-classifier", description=__doc__)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--eye", help="eye folder (default: the installed one)")
    ap.add_argument(
        "--threads",
        type=int,
        help="CPU threads for the eye (default: all; fewer keeps the PC usable)",
    )
    ap.add_argument("--no-cache", action="store_true", help="do not use the fingerprint memory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("eye", help="install, download or check the eye")
    s.add_argument("action", choices=["install", "download", "check"])
    s.add_argument(
        "source", nargs="?", help="folder (install) or URL (download; default: the official eye)"
    )
    s.add_argument("--dest", help="where to put it (default: the user data folder)")
    s.set_defaults(fn=cmd_eye)

    s = sub.add_parser("new", help="create a task")
    s.add_argument("task")
    s.add_argument("--classes", required=True, help="comma-separated class names")
    s.add_argument("--images-per-example", type=int, required=True)
    s.set_defaults(fn=cmd_new)

    s = sub.add_parser("add", help="add labelled examples from a CSV (id, class, images, group)")
    s.add_argument("task")
    s.add_argument("--csv", required=True)
    s.set_defaults(fn=cmd_add)

    for name, fn, hlp in (
        ("counts", cmd_counts, "examples per class and part"),
        ("train", cmd_train, "first training + test report"),
        ("status", cmd_status, "what the self-improvement loop sees"),
        ("versions", cmd_versions, "all judges, the active one starred"),
    ):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("task")
        s.set_defaults(fn=fn)

    s = sub.add_parser("report", help="test report of a judge (default: active)")
    s.add_argument("task")
    s.add_argument("--version")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("classify", help="probabilities for ONE item given by its images")
    s.add_argument("task")
    s.add_argument("images", nargs="+")
    s.add_argument("--id", help="keep the fingerprints pending a confirmation")
    s.set_defaults(fn=cmd_classify)

    s = sub.add_parser("confirm", help="a person confirmed or corrected an item's class")
    s.add_argument("task")
    s.add_argument("id")
    s.add_argument("label")
    s.add_argument(
        "--implicit", action="store_true", help="class left unchanged, not explicitly confirmed"
    )
    s.add_argument("--images", nargs="*", help="needed when there is no pending prediction")
    s.add_argument("--group")
    s.set_defaults(fn=cmd_confirm)

    s = sub.add_parser("improve", help="retrain if enough new examples; keep only a better judge")
    s.add_argument("task")
    s.add_argument("--force", action="store_true", help="retrain even below the threshold")
    s.set_defaults(fn=cmd_improve)

    s = sub.add_parser("activate", help="make a version the active judge (roll back)")
    s.add_argument("task")
    s.add_argument("version")
    s.set_defaults(fn=cmd_activate)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except FastClassifierError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
