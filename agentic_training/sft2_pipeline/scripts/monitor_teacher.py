#!/usr/bin/env python3
"""Monitor Luna teacher correction and write live/final local reports."""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PIPELINE_ROOT / "data"
REPORT_ROOT = PIPELINE_ROOT / "reports"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def process_alive(pattern: str) -> bool:
    result = subprocess.run(
        ["pgrep", "-f", pattern],
        text=True,
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def classify_teacher_error(message: str) -> str:
    lowered = message.lower()
    if "expecting" in lowered or "json" in lowered and "delimiter" in lowered:
        return "json_parse"
    if "connection refused" in lowered or "tunnel error" in lowered:
        return "connection"
    if "timeout" in lowered:
        return "timeout"
    if "rate" in lowered or "429" in lowered:
        return "rate_limit"
    return "other"


def latest_teacher_start() -> tuple[float, str]:
    log_path = PIPELINE_ROOT / "logs/overnight.log"
    if not log_path.exists():
        return 0.0, "unknown"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for index in range(len(lines) - 1, 0, -1):
        if lines[index].strip() != "stage=teacher":
            continue
        matched = re.fullmatch(r"\[(.+)]", lines[index - 1].strip())
        if matched:
            value = datetime.fromisoformat(matched.group(1)).astimezone()
            return value.timestamp(), value.isoformat(timespec="seconds")
    return 0.0, "unknown"


def action_counts(records: list[dict[str, Any]]) -> collections.Counter[str]:
    counts: collections.Counter[str] = collections.Counter()
    for record in records:
        for event in record.get("events", []):
            counts[event.get("output", {}).get("action", {}).get("type", "unknown")] += 1
    return counts


def snapshot(expected: int) -> dict[str, Any]:
    manifest_path = DATA_ROOT / "MANIFEST.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {"tasks": []}
    task_meta = {row["task_id"]: row for row in manifest.get("tasks", [])}

    selected = {
        path.stem: load_json(path)
        for path in sorted((DATA_ROOT / "selected_rollouts").glob("*.json"))
    }
    reviews = {
        path.stem: load_json(path)
        for path in sorted((DATA_ROOT / "teacher_reviews").glob("*.json"))
    }
    corrected = {
        path.stem: load_json(path)
        for path in sorted((DATA_ROOT / "corrected_trajectories").glob("*.json"))
    }

    teacher_started_at, teacher_started_text = latest_teacher_start()
    current_review_ids = {
        path.stem
        for path in (DATA_ROOT / "teacher_reviews").glob("*.json")
        if path.stat().st_mtime >= teacher_started_at
    }

    accepted_ids = {
        task_id
        for task_id, record in corrected.items()
        if record.get("quality_gate", {}).get("passed")
    }
    preaccepted_ids = {
        task_id
        for task_id in accepted_ids
        if (DATA_ROOT / "corrected_trajectories" / f"{task_id}.json").stat().st_mtime
        < teacher_started_at
    }
    processed_ids = current_review_ids | preaccepted_ids
    selected_passed = {
        task_id
        for task_id, record in selected.items()
        if record.get("quality_gate", {}).get("passed")
    }
    improved_ids = accepted_ids - selected_passed

    attempts = [
        attempt
        for task_id, record in reviews.items()
        if task_id in current_review_ids
        for attempt in record.get("attempts", [])
    ]
    error_types: collections.Counter[str] = collections.Counter()
    for attempt in attempts:
        if attempt.get("teacher_error"):
            error_types[classify_teacher_error(attempt["teacher_error"])] += 1

    accepted_records = [corrected[task_id] for task_id in sorted(accepted_ids)]
    selected_records = [selected[task_id] for task_id in sorted(selected)]
    selected_actions = action_counts(selected_records)
    corrected_actions = action_counts(accepted_records)

    repair_with_edit = 0
    report_added = 0
    run_success_gain = []
    event_deltas = []
    family_stats: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"reviewed": 0, "corrected": 0, "accepted": 0}
    )
    for task_id in processed_ids:
        family_stats[task_meta.get(task_id, {}).get("family", "unknown")]["reviewed"] += 1
    for task_id, record in corrected.items():
        family = task_meta.get(task_id, {}).get("family", "unknown")
        family_stats[family]["corrected"] += 1
        if task_id not in accepted_ids:
            continue
        family_stats[family]["accepted"] += 1
        source = selected.get(task_id, {})
        source_types = [event["output"]["action"]["type"] for event in source.get("events", [])]
        fixed_types = [event["output"]["action"]["type"] for event in record.get("events", [])]
        if "edit" in fixed_types and "edit" not in source_types:
            repair_with_edit += 1
        if "report" in fixed_types and "report" not in source_types:
            report_added += 1
        source_runs = source.get("quality_gate", {}).get("successful_runs", 0)
        fixed_runs = record.get("quality_gate", {}).get("successful_runs", 0)
        run_success_gain.append(fixed_runs - source_runs)
        event_deltas.append(len(record.get("events", [])) - len(source.get("events", [])))

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    reviewed_count = len(processed_ids)
    accepted_count = len(accepted_ids)
    corrected_count = len(corrected)
    return {
        "timestamp": now,
        "teacher_run_started": teacher_started_text,
        "expected_tasks": expected,
        "teacher_process_alive": process_alive("teacher_repair.py"),
        "reviewed": reviewed_count,
        "reviewed_this_run": len(current_review_ids),
        "preaccepted_before_run": len(preaccepted_ids),
        "stored_review_records": len(reviews),
        "remaining": max(expected - reviewed_count, 0),
        "corrected": corrected_count,
        "accepted": accepted_count,
        "acceptance_rate_of_reviewed": accepted_count / reviewed_count if reviewed_count else 0.0,
        "acceptance_rate_of_replayed": accepted_count / corrected_count if corrected_count else 0.0,
        "student_originally_passed": len(selected_passed),
        "teacher_improved_to_pass": len(improved_ids),
        "attempts": len(attempts),
        "teacher_errors": sum(error_types.values()),
        "teacher_error_types": dict(sorted(error_types.items())),
        "schema_errors": sum(bool(attempt.get("schema_error")) for attempt in attempts),
        "replay_attempts": sum(bool(attempt.get("replay_status")) for attempt in attempts),
        "repair_patterns": {
            "new_edit_closures": repair_with_edit,
            "reports_added": report_added,
            "average_successful_run_gain": (
                sum(run_success_gain) / len(run_success_gain) if run_success_gain else 0.0
            ),
            "average_event_delta": sum(event_deltas) / len(event_deltas) if event_deltas else 0.0,
        },
        "selected_action_counts": dict(sorted(selected_actions.items())),
        "accepted_action_counts": dict(sorted(corrected_actions.items())),
        "family_stats": dict(sorted(family_stats.items())),
        "latest_accepted": sorted(accepted_ids)[-10:],
        "completed": reviewed_count >= expected and not process_alive("teacher_repair.py"),
    }


def render_live(value: dict[str, Any]) -> str:
    rate = 100 * value["acceptance_rate_of_reviewed"]
    replay_rate = 100 * value["acceptance_rate_of_replayed"]
    errors = ", ".join(f"{key}={count}" for key, count in value["teacher_error_types"].items()) or "无"
    return f"""# Luna 教师修正实时状态

- 更新时间：{value['timestamp']}
- 本轮教师启动：{value['teacher_run_started']}
- 教师进程：{'运行中' if value['teacher_process_alive'] else '未运行'}
- 本轮新审校：{value['reviewed_this_run']}
- 重启前已通过并跳过：{value['preaccepted_before_run']}
- 有效总进度：{value['reviewed']} / {value['expected_tasks']}
- 剩余：{value['remaining']}
- 已生成重放轨迹：{value['corrected']}
- 质量门禁通过：{value['accepted']}
- 相对已审校通过率：{rate:.2f}%
- 相对已重放通过率：{replay_rate:.2f}%
- 学生原始通过：{value['student_originally_passed']}
- 教师新增修正通过：{value['teacher_improved_to_pass']}
- 教师调用错误：{value['teacher_errors']}（{errors}）
- Schema 错误：{value['schema_errors']}
- 重放尝试：{value['replay_attempts']}

## 修正模式

- 新增 edit 修复闭环：{value['repair_patterns']['new_edit_closures']}
- 补全最终 report：{value['repair_patterns']['reports_added']}
- 平均成功 run 增量：{value['repair_patterns']['average_successful_run_gain']:.2f}
- 平均轨迹步数变化：{value['repair_patterns']['average_event_delta']:.2f}

## 最近通过

{', '.join(value['latest_accepted']) or '暂无'}
"""


def render_final(value: dict[str, Any], history: list[dict[str, Any]]) -> str:
    family_lines = []
    for family, stats in value["family_stats"].items():
        family_lines.append(
            f"| {family} | {stats['reviewed']} | {stats['corrected']} | {stats['accepted']} |"
        )
    error_lines = [
        f"- `{name}`：{count}" for name, count in value["teacher_error_types"].items()
    ] or ["- 无"]
    action_lines = []
    all_actions = sorted(set(value["selected_action_counts"]) | set(value["accepted_action_counts"]))
    for action in all_actions:
        action_lines.append(
            f"| {action} | {value['selected_action_counts'].get(action, 0)} | "
            f"{value['accepted_action_counts'].get(action, 0)} |"
        )
    started = history[0]["timestamp"] if history else value["timestamp"]
    return f"""# GPT-5.6 Luna 教师修正报告

## 执行概况

- 监控开始：{started}
- 教师阶段结束：{value['timestamp']}
- 公开题目总数：{value['expected_tasks']}
- 已审校：{value['reviewed']}
- 生成可重放轨迹：{value['corrected']}
- 最终质量门禁通过：{value['accepted']}
- 学生原始完成：{value['student_originally_passed']}
- 经教师修正后新增通过：{value['teacher_improved_to_pass']}
- 已重放轨迹通过率：{100 * value['acceptance_rate_of_replayed']:.2f}%

教师只接收公开题目、学生动作和真实环境观测；verifier、隐藏答案和 benchmark 未发送给外部模型。所有教师动作均在本地干净工作区重放，报告中的通过结果来自本地质量门禁。

## 修正行为

- 新增 `read/edit/run` 修复闭环：{value['repair_patterns']['new_edit_closures']}
- 补全最终 `report`：{value['repair_patterns']['reports_added']}
- 平均成功 run 增量：{value['repair_patterns']['average_successful_run_gain']:.2f}
- 平均轨迹步数变化：{value['repair_patterns']['average_event_delta']:.2f}

| Action | 学生优选轨迹 | 教师通过轨迹 |
|---|---:|---:|
{chr(10).join(action_lines)}

## 调用与格式稳定性

- 教师总尝试：{value['attempts']}
- 教师调用错误：{value['teacher_errors']}
- Schema 错误：{value['schema_errors']}
- 本地重放尝试：{value['replay_attempts']}

{chr(10).join(error_lines)}

## 任务族结果

| 任务族 | 已审校 | 已重放 | 通过 |
|---|---:|---:|---:|
{chr(10).join(family_lines)}

## 结论

Luna 的价值以“原始未完成轨迹被修正并通过本地门禁”的数量衡量，而不是以教师文本自评衡量。只有结构合法、真实执行成功、输出齐全、硬约束与隔离 verifier 均通过的轨迹才进入后续 SFT 数据构建。
"""


def append_history(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--expected", type=int, default=500)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    history_path = REPORT_ROOT / "teacher_progress.jsonl"
    while True:
        value = snapshot(args.expected)
        atomic_write(REPORT_ROOT / "TEACHER_LIVE_STATUS.json", json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        atomic_write(REPORT_ROOT / "TEACHER_LIVE_STATUS.md", render_live(value))
        append_history(history_path, value)
        print(
            f"[{value['timestamp']}] reviewed={value['reviewed']}/{args.expected} "
            f"corrected={value['corrected']} accepted={value['accepted']} "
            f"errors={value['teacher_errors']}",
            flush=True,
        )
        if value["completed"]:
            history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
            atomic_write(REPORT_ROOT / "TEACHER_CORRECTION_REPORT.md", render_final(value, history))
            atomic_write(REPORT_ROOT / "TEACHER_CORRECTION_REPORT.json", json.dumps(value, ensure_ascii=False, indent=2) + "\n")
            print(f"final report: {REPORT_ROOT / 'TEACHER_CORRECTION_REPORT.md'}", flush=True)
            return 0
        if args.once:
            return 0
        time.sleep(max(args.interval, 5))


if __name__ == "__main__":
    raise SystemExit(main())
