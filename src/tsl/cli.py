"""tsl data | teacher | dev | heldout --confirm | systems | report | check"""
from __future__ import annotations

import argparse
import json
import sys

from tsl.paths import ARTIFACTS, REPORTS


def _write(name: str, data: dict) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / name).write_text(json.dumps(data, indent=1, default=float) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tsl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("data", "teacher", "dev", "systems", "report", "check"):
        sub.add_parser(c)
    h = sub.add_parser("heldout")
    h.add_argument("--confirm", action="store_true")
    args = ap.parse_args(argv)
    from tsl.config import load
    cfg = load()
    if args.cmd == "data":
        from tsl.data.tokens import prepare
        man = prepare(cfg, force=True)
        _write("data.json", man)
    elif args.cmd == "teacher":
        from tsl.train.teacher import train
        train(cfg)
        _write("teacher.json", json.loads((ARTIFACTS / "teacher.json").read_text()))
    elif args.cmd == "dev":
        from tsl.lab.study import run_split
        _write("dev.json", run_split("dev", cfg))
    elif args.cmd == "systems":
        from tsl.lab.systems import run
        _write("systems.json", run(cfg))
    elif args.cmd == "heldout":
        from tsl.lab import lock
        from tsl.lab.study import run_split
        if lock.LOCK.exists():
            print("held-out has already run once; see docs/HELDOUT_LOG.md", file=sys.stderr)
            return 1
        if not args.confirm:
            print("held-out runs once. Re-run with --confirm after configs/evals.yml is final.", file=sys.stderr)
            return 1
        _write("heldout.json", run_split("heldout", cfg))
        lock.write()
    elif args.cmd == "report":
        from tsl.lab.report import render
        render()
    elif args.cmd == "check":
        from tsl.lab.report import check
        return check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
