#!/usr/bin/env python3
"""Distill generic prompt rules from accepted training-split teacher reviews."""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any, Dict

from common import DATA_ROOT, PIPELINE_ROOT, CodexClient, OpenAICompatibleClient, extract_json_object, read_json, write_json, write_jsonl


def normalize_rule(text: str) -> str:
    text = re.sub(r"SFT2_\d+", "<TASK>", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "<N>", text)
    text = re.sub(r"[A-Za-z0-9_.-]+\.(?:csv|json|py|md)", "<FILE>", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def obviously_specific(text: str) -> bool:
    return bool(re.search(r"SFT2_\d+|LAO_\d+|test/data/[A-Za-z0-9_.-]+|submission/[A-Za-z0-9_.-]+", text))


def collect(review_root: Path, manifest: Dict[str, Any]) -> list[Dict[str, Any]]:
    task_meta = {row["task_id"]: row for row in manifest["tasks"]}
    rows = []
    for path in sorted(review_root.glob("*.json")):
        record = read_json(path)
        meta = task_meta.get(record["task_id"])
        if not meta or meta["split"] != "train" or not record.get("accepted"):
            continue
        review = record.get("final_review") or {}
        for candidate in review.get("rule_candidates", []):
            if obviously_specific(candidate["rule"]):
                continue
            rows.append({"task_id": record["task_id"], "family": meta["family"], **candidate})
    return rows


def deterministic_distill(candidates: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    groups: Dict[str, list[Dict[str, Any]]] = collections.defaultdict(list)
    for row in candidates:
        groups[normalize_rule(row["rule"])].append(row)
    rules = []
    for _, rows in groups.items():
        families = sorted({row["family"] for row in rows})
        if len(families) < 3:
            continue
        representative = max(rows, key=lambda row: len(row["rule"]))
        rules.append({
            "rule": representative["rule"],
            "failure_mode": representative["failure_mode"],
            "support_tasks": len({row["task_id"] for row in rows}),
            "support_families": families,
            "source": "teacher_candidates_deterministic_merge",
        })
    return sorted(rules, key=lambda row: (-len(row["support_families"]), -row["support_tasks"], row["rule"]))[:30]


def model_distill(candidates: list[Dict[str, Any]], client: Any) -> list[Dict[str, Any]]:
    instruction = (PIPELINE_ROOT / "prompts/rule_distillation.md").read_text(encoding="utf-8")
    raw = client.complete(
        [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps({"candidates": candidates, "output": {"rules": [{"rule": "...", "failure_mode": "...", "support_task_ids": ["..."]}]}}, ensure_ascii=False)},
        ],
        temperature=0.1,
        top_p=0.9,
        max_tokens=8000,
    )
    value = extract_json_object(raw)
    result = []
    source = {row["task_id"]: row["family"] for row in candidates}
    for row in value.get("rules", [])[:30]:
        if not row.get("rule") or obviously_specific(row["rule"]):
            continue
        tasks = sorted(set(row.get("support_task_ids", [])))
        families = sorted({source[task] for task in tasks if task in source})
        if len(families) < 3:
            continue
        result.append({
            "rule": row["rule"],
            "failure_mode": row.get("failure_mode", "多个任务族中出现的通用失败模式"),
            "support_tasks": len(tasks),
            "support_families": families,
            "source": "teacher_model_distillation",
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", type=Path, default=DATA_ROOT / "teacher_reviews")
    parser.add_argument("--output-root", type=Path, default=DATA_ROOT / "rules")
    parser.add_argument("--backend", choices=["deterministic", "codex", "openai"], default="deterministic")
    parser.add_argument("--model", default="")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--base-url", default="http://127.0.0.1:9000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    args = parser.parse_args()
    manifest = read_json(DATA_ROOT / "MANIFEST.json")
    candidates = collect(args.review_root, manifest)
    write_jsonl(args.output_root / "candidates.jsonl", candidates)
    if args.backend == "codex":
        try:
            rules = model_distill(
                candidates,
                CodexClient(args.model, reasoning_effort=args.reasoning_effort),
            )
        except Exception as exc:
            print(f"[rules] Codex distillation failed, using deterministic fallback: {exc}")
            rules = deterministic_distill(candidates)
    elif args.backend == "openai":
        rules = model_distill(candidates, OpenAICompatibleClient(args.base_url, args.model, args.api_key))
    else:
        rules = deterministic_distill(candidates)
    write_json(args.output_root / "prompt_rules.json", {"rule_count": len(rules), "rules": rules})
    lines = ["# SFT-2 通用经验补充", "", "以下规则来自训练集真实 rollout 的跨任务审校，不包含具体题目的答案或算法：", ""]
    lines.extend(f"- {row['rule']}" for row in rules)
    (args.output_root / "prompt_addendum.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"candidates": len(candidates), "rules": len(rules), "output": str(args.output_root)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
