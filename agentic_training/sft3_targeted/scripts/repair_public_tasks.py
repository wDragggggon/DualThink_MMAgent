#!/usr/bin/env python3
"""Repair deterministic omissions in already-generated SFT3 public tasks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "agentic_training/sft3_targeted/data"
LEXICON = {"good": 2, "great": 3, "useful": 2, "bad": -2, "poor": -3, "slow": -1, "neutral": 0}


def write_lexicon(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["word", "score"])
        writer.writeheader()
        writer.writerows({"word": word, "score": score} for word, score in LEXICON.items())


def patch_problem(path: Path) -> bool:
    problem: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    lexicon_path = "test/data/lexicon.csv"
    changed = False
    if not any(item.get("path") == lexicon_path for item in problem["input_files"]):
        problem["input_files"].append({"path": lexicon_path, "description": "公开情感词及其整数分值。"})
        changed = True
    additions = {"word": "情感词。", "score": "该情感词对应的整数分值。"}
    for key, value in additions.items():
        if problem["data_dictionary"].get(key) != value:
            problem["data_dictionary"][key] = value
            changed = True
    if changed:
        path.write_text(json.dumps(problem, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return changed


def main() -> int:
    manifest = json.loads((DATA_ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    repaired = 0
    for item in manifest["tasks"]:
        if item["family"] != "sentiment_lexicon":
            continue
        task_root = DATA_ROOT / "tasks" / item["task_id"]
        lexicon_path = task_root / "test/data/lexicon.csv"
        write_lexicon(lexicon_path)
        repaired += int(patch_problem(task_root / "test/test.json"))
    print(json.dumps({"sentiment_tasks": 10, "problem_files_updated": repaired}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
