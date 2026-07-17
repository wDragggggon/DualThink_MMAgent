#!/usr/bin/env python3
"""Use GPT-5.4 to rewrite replayed rationales, then replay them once more."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentic_training.harness.client import extract_json_object
from agentic_training.harness.schemas import REGISTRY
from tools.teacher_rollout.gpt54_harness_rollout import CodexGPT54Client
from tools.trajectory_distillation.replay_clean_actions import replay_variant


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}-{threading.get_ident()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def dynamic_input(text: str, first: bool) -> str:
    if first:
        return text
    markers = [
        "\n# Summary", "\n# Observation", "\n# 当前进度", "\n# 工作文件",
        "\n# 最新环境反馈", "\n# 已读取的相关文件",
    ]
    positions = [text.find(marker) for marker in markers if text.find(marker) >= 0]
    return text[min(positions):].strip() if positions else text


def refinement_prompt(trajectory: dict[str, Any]) -> str:
    turns = []
    for index, event in enumerate(trajectory["events"]):
        turns.append({
            "turn_id": event["turn_id"],
            "model_input": dynamic_input(event["input"], index == 0),
            "action": event["output"]["action"],
            "old_reason": event["output"].get("reason", ""),
            "environment_result": event["environment_result"],
            "files_changed": event.get("files_changed", []),
        })
    payload = json.dumps({"task_id": trajectory["task_id"], "turns": turns}, ensure_ascii=False)
    return f"""你正在把一条已经由新版 Harness 成功重放的 Agent 轨迹精炼为4B模型的 Protocol Warm-up 监督数据。

任务只允许改写每轮的 reason，不得修改、补充或删除 action。不要调用工具，不要输出 Markdown。

reason 使用自然的最小充分推理：
- 明确的 run 或 finish 通常1至3句；
- 数据理解和算法选择通常3至6句；
- 约束冲突、运行错误或修复取舍可以4至8句；
- 句数不是硬格式，不要写“当前状态：”“目标差距：”等标签；
- 只保留影响当前动作的事实、关键差距、策略依据和预期反馈；
- 不逐项复述题面、文件列表或协议，不为了显得深入而枚举无关方案；
- 语言应自然、有信息量，不让每轮使用同一种开头或固定话术；
- 不出现 benchmark、评估器、verifier、隐藏答案、教师、训练样本等内部措辞；
- 不虚构当轮输入中尚未出现的执行结果。

只输出一个JSON对象：
{{"turns":[{{"turn_id":0,"reason":"..."}}]}}
必须覆盖输入中的全部turn_id，顺序一致，不得包含其他字段。

待精炼轨迹：
{payload}
"""


def parse_refinement(response: str, trajectory: dict[str, Any]) -> list[dict[str, str | int]]:
    value = extract_json_object(response)
    if set(value) != {"turns"} or not isinstance(value["turns"], list):
        raise ValueError("response must contain only a turns array")
    expected = [event["turn_id"] for event in trajectory["events"]]
    actual = [item.get("turn_id") for item in value["turns"]]
    if actual != expected:
        raise ValueError(f"turn ids mismatch: expected={expected}, actual={actual}")
    for item in value["turns"]:
        if set(item) != {"turn_id", "reason"}:
            raise ValueError("each refinement must contain turn_id/reason")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            raise ValueError("reason must be a non-empty string")
        if len(item["reason"]) > 1200:
            raise ValueError("refined text exceeds Action Schema limits")
    return value["turns"]


def process_task(
    replay_path: Path,
    *,
    task_root: Path,
    output_root: Path,
    client_settings: dict[str, Any],
    sandbox: str,
    command_timeout: int,
) -> dict[str, Any]:
    trajectory = json.loads(replay_path.read_text(encoding="utf-8"))
    task_id = trajectory["task_id"]
    call_dir = output_root / "refinement_calls" / task_id
    client = CodexGPT54Client(**client_settings)
    call = client.complete(
        prompt=refinement_prompt(trajectory),
        thread_id=None,
        call_dir=call_dir,
        call_name="refine",
    )
    result: dict[str, Any] = {"task_id": task_id, "accepted": False, "error": ""}
    if not call.ok:
        result["error"] = call.error
        atomic_json(output_root / "refinement_results" / f"{task_id}.json", result)
        return result
    try:
        refinements = parse_refinement(call.response, trajectory)
        outputs = []
        for event, refinement in zip(trajectory["events"], refinements):
            output = {
                "reason": refinement["reason"].strip(),
                "action": event["output"]["action"],
            }
            REGISTRY.validate_action(output)
            outputs.append(output)
        verified, error = replay_variant(
            task_dir=task_root / task_id,
            session_dir=output_root / "refined_sessions" / task_id,
            outputs=outputs,
            sandbox=sandbox,
            command_timeout=command_timeout,
        )
        accepted = bool(
            verified.get("terminal_status") == "completed"
            and verified.get("quality_gate", {}).get("passed", False)
        )
        result.update({
            "accepted": accepted,
            "turns": len(verified.get("events", [])),
            "terminal_status": verified.get("terminal_status"),
            "error": error,
        })
        if accepted:
            verified.update({
                "model": "gpt-5.4-refined",
                "source_trajectory": str(replay_path),
                "distillation_stage": "reason_refinement",
            })
            atomic_json(output_root / "refined" / f"{task_id}.json", verified)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    atomic_json(output_root / "refinement_results" / f"{task_id}.json", result)
    return result


def write_report(output_root: Path, results: list[dict[str, Any]]) -> None:
    accepted = sum(item["accepted"] for item in results)
    errors = Counter(
        (item.get("error") or item.get("terminal_status") or "unknown").split(":", 1)[0]
        for item in results if not item["accepted"]
    )
    lines = [
        "# GPT-5.4 推理精炼报告", "",
        f"- 提交精炼：{len(results)}",
        f"- 重放验证通过：{accepted}",
        f"- 需要重试或重新求解：{len(results) - accepted}", "",
        "## 失败类别", "",
    ]
    lines.extend(f"- `{name}`: {count}" for name, count in sorted(errors.items()))
    (output_root / "REFINEMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_json(output_root / "refinement_summary.json", {
        "submitted": len(results),
        "accepted": accepted,
        "requires_rollout": len(results) - accepted,
        "rerun_task_ids": sorted(item["task_id"] for item in results if not item["accepted"]),
    })
    with (output_root / "refined.jsonl").open("w", encoding="utf-8") as stream:
        for item in sorted(results, key=lambda value: value["task_id"]):
            path = output_root / "refined" / f"{item['task_id']}.json"
            if path.is_file():
                stream.write(json.dumps(json.loads(path.read_text()), ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-root", type=Path, default=Path("runs/gpt54_protocol_rebuild"))
    parser.add_argument("--task-root", type=Path, default=Path("agentic_training/problems/tasks"))
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"), default="medium")
    parser.add_argument("--model-timeout", type=int, default=900)
    parser.add_argument("--call-retries", type=int, default=5)
    parser.add_argument("--sandbox", choices=("bubblewrap", "process"), default="bubblewrap")
    parser.add_argument("--allow-unsafe-process", action="store_true")
    parser.add_argument("--command-timeout", type=int, default=180)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.sandbox == "process" and not args.allow_unsafe_process:
        raise SystemExit("process sandbox requires --allow-unsafe-process")
    paths = sorted((args.replay_root / "replayed").glob("TASK_*.json"))
    if args.limit:
        paths = paths[:args.limit]
    settings = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "timeout_sec": args.model_timeout,
        "call_retries": args.call_retries,
    }
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                process_task,
                path,
                task_root=args.task_root,
                output_root=args.replay_root,
                client_settings=settings,
                sandbox=args.sandbox,
                command_timeout=args.command_timeout,
            ): path
            for path in paths
        }
        for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            print(f"[refine] {index}/{len(paths)} {result['task_id']} accepted={result['accepted']}", flush=True)
    write_report(args.replay_root, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
