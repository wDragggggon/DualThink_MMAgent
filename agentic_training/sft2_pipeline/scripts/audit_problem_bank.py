#!/usr/bin/env python3
"""Audit structural diversity and public/private separation of the 500-task bank."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

from common import DATA_ROOT, read_json, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    manifest = read_json(args.data_root / "MANIFEST.json")
    titles, task_texts, schemas, errors = set(), set(), set(), []
    family_counts = Counter()
    for meta in manifest["tasks"]:
        root = args.data_root / "tasks" / meta["task_id"]
        problem = read_json(root / "test/test.json")
        family_counts[meta["family"]] += 1
        titles.add(problem["title"])
        task_texts.add(problem["task"])
        serialized = json.dumps(problem, ensure_ascii=False).lower()
        if "benchmark" in serialized or "private/" in serialized:
            errors.append(f"public_leak:{meta['task_id']}")
        signature = []
        for spec in problem["input_files"]:
            path = root / spec["path"]
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"missing_input:{meta['task_id']}:{spec['path']}")
                continue
            with path.open(encoding="utf-8", newline="") as stream:
                header = next(csv.reader(stream), [])
            signature.append((Path(spec["path"]).name, tuple(header)))
        schemas.add(tuple(signature))
        if not (root / "verifier/verifier.json").is_file():
            errors.append(f"missing_verifier:{meta['task_id']}")
    report: Dict[str, Any] = {
        "task_count": manifest["task_count"],
        "family_count": len(family_counts),
        "tasks_per_family": dict(family_counts),
        "unique_titles": len(titles),
        "unique_task_requirements": len(task_texts),
        "unique_input_schema_signatures": len(schemas),
        "split_counts": manifest["split_counts"],
        "public_private_leaks": sum(error.startswith("public_leak") for error in errors),
        "errors": errors,
        "status": "passed" if not errors and len(family_counts) == 50 and set(family_counts.values()) == {10} and len(schemas) >= 45 else "failed",
    }
    write_json(args.data_root / "PROBLEM_BANK_AUDIT.json", report)
    lines = [
        "# SFT-2 题库审计",
        "",
        f"- 题目：{report['task_count']}",
        f"- 任务族：{report['family_count']}",
        f"- 唯一标题：{report['unique_titles']}",
        f"- 唯一任务要求骨架：{report['unique_task_requirements']}",
        f"- 唯一输入 schema 签名：{report['unique_input_schema_signatures']}",
        f"- 划分：{report['split_counts']}",
        f"- 公开/私有泄漏：{report['public_private_leaks']}",
        f"- 状态：{report['status']}",
        "",
        "## 每类数量",
        "",
    ]
    lines.extend(f"- `{family}`：{count}" for family, count in sorted(family_counts.items()))
    (args.data_root / "PROBLEM_BANK_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
