#!/usr/bin/env python3
"""Initialize and inspect a recoverable PGRT cycle without launching training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .state import initialize_cycle, load_cycle, record_stage


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config root must be an object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--root", type=Path, required=True)
    init.add_argument("--config", type=Path, required=True)
    init.add_argument("--overwrite", action="store_true")
    status = sub.add_parser("status")
    status.add_argument("--root", type=Path, required=True)
    mark = sub.add_parser("mark")
    mark.add_argument("--root", type=Path, required=True)
    mark.add_argument("--fold", required=True)
    mark.add_argument("--stage", required=True)
    mark.add_argument("--evidence", default="")
    args = parser.parse_args(argv)
    if args.command == "init":
        value = initialize_cycle(args.root, _read(args.config), overwrite=args.overwrite)
    elif args.command == "status":
        value = load_cycle(args.root)
    else:
        value = record_stage(args.root, args.fold, args.stage, evidence=args.evidence)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
