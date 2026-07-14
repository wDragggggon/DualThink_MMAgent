#!/usr/bin/env python3
"""Summarize adaptive SFT3 repair progress and remaining failure classes."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORT_JSON = ROOT / "reports/ADAPTIVE_REPAIR_STATUS.json"
REPORT_MD = ROOT / "reports/ADAPTIVE_REPAIR_STATUS.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot() -> dict[str, Any]:
    manifest = load(DATA / "MANIFEST.json")
    task_ids = {row["task_id"] for row in manifest["tasks"]}
    families = {row["task_id"]: row["family"] for row in manifest["tasks"]}
    reviews = {path.stem: load(path) for path in (DATA / "teacher_reviews").glob("SFT3_*.json")}
    corrected = {path.stem: load(path) for path in (DATA / "corrected_trajectories").glob("SFT3_*.json")}
    accepted = {task_id for task_id, row in corrected.items() if row.get("quality_gate", {}).get("passed")}
    no_valid_correction = task_ids - set(corrected)
    failed_corrected = set(corrected) - accepted
    terminal = Counter()
    private_family = Counter()
    private_error = Counter()
    teacher_error = Counter()
    for task_id in task_ids - accepted:
        row = corrected.get(task_id)
        if row:
            terminal[row.get("terminal_status", "unknown")] += 1
            private = row.get("private_evaluation", {})
            if row.get("quality_gate", {}).get("public_passed") and not row.get("quality_gate", {}).get("private_evaluator_passed"):
                private_family[private.get("family", "unknown")] += 1
                for error in private.get("errors", []):
                    private_error[error.split(":", 1)[0]] += 1
        review = reviews.get(task_id, {})
        for attempt in review.get("attempts", []):
            if "teacher_error" in attempt:
                teacher_error["teacher_error"] += 1
            if "schema_error" in attempt:
                teacher_error["schema_error"] += 1
    return {
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total": len(task_ids),
        "reviewed": len(reviews),
        "corrected": len(corrected),
        "accepted": len(accepted),
        "remaining": len(task_ids - accepted),
        "acceptance_rate": len(accepted) / len(task_ids),
        "no_valid_correction": len(no_valid_correction),
        "failed_corrected": len(failed_corrected),
        "no_valid_correction_families": dict(Counter(families[item] for item in no_valid_correction)),
        "failed_corrected_families": dict(Counter(families[item] for item in failed_corrected)),
        "remaining_terminal": dict(terminal),
        "private_failure_families": dict(private_family),
        "private_error_types": dict(private_error),
        "teacher_attempt_errors": dict(teacher_error),
        "remaining_task_ids": sorted(task_ids - accepted),
    }


def main() -> int:
    result = snapshot()
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# SFT3 自适应修复状态",
        "",
        f"- 更新时间：{result['updated_at']}",
        f"- 已审校：{result['reviewed']} / {result['total']}",
        f"- 已接收：{result['accepted']} / {result['total']}（{result['acceptance_rate']:.2%}）",
        f"- 待修复：{result['remaining']}",
        f"- 尚无可执行修正版：{result['no_valid_correction']}（优先处理网络与教师调用失败）",
        f"- 已有修正版但验证失败：{result['failed_corrected']}（需要算法、约束或协议修复）",
        f"- 剩余终态：`{result['remaining_terminal']}`",
        f"- 无修正版题族：`{result['no_valid_correction_families']}`",
        f"- 验证失败题族：`{result['failed_corrected_families']}`",
        f"- 私有失败题族：`{result['private_failure_families']}`",
        f"- 私有失败类型：`{result['private_error_types']}`",
        f"- 教师调用/Schema 错误：`{result['teacher_attempt_errors']}`",
        "",
        "未通过任务不会被强行写入训练集；达到重试上限后进入 remaining_task_ids 隔离清单。",
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
