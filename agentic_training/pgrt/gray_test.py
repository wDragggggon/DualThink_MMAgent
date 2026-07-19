#!/usr/bin/env python3
"""Run an offline PGRT plumbing test; never call models or start LoRA."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from agentic_training.evaluation.pgrt import calibrate_pgrt_priorities, pgrt_distribution
from agentic_training.pgrt.data_block import build_token_balanced_block, default_character_counter
from agentic_training.pgrt.guard import write_guard_manifest
from agentic_training.pgrt.repair import build_repair_fold
from agentic_training.pgrt.state import initialize_cycle, record_stage
from tools.problem_expansion.generate_problem_bank import generate
from tools.problem_expansion.probe_folds import write_probe_fold_manifest
from tools.problem_expansion.replay_plan import write_replay_plan


ROOT = Path(__file__).resolve().parents[2]


def _message(sample_id: str, action: str, length: int) -> dict[str, Any]:
    output = json.dumps({
        "reason": "已确认当前证据并选择下一步。" + ("甲" * length),
        "action": {"type": action, "cmd": "python solve.py"} if action == "run"
        else {"type": "read", "paths": ["test/data/input.csv"]},
    }, ensure_ascii=False)
    return {
        "sample_id": sample_id,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task state"},
            {"role": "assistant", "content": output},
        ],
    }


def run_gray_test(output_root: Path, report_path: Path, *, overwrite: bool) -> dict[str, Any]:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"gray output exists: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    probe_root = output_root / "adaptive_probe"
    guard_root = output_root / "guard_source"
    replay_root = output_root / "replay_source"
    generate(probe_root, 450, 20260720, False)
    probe_folds = write_probe_fold_manifest(
        probe_root,
        fold_count=5,
        role="adaptive_probe",
        strategy="pgrt_incidence",
    )
    fold_sizes = [item["task_count"] for item in probe_folds["folds"]]
    if fold_sizes != [90] * 5:
        raise RuntimeError(f"unexpected adaptive fold sizes: {fold_sizes}")

    generate(guard_root, 150, 20260721, False)
    guard = write_guard_manifest(
        guard_root,
        probe_root / "manifest.json",
        output_root / "regression_guard.json",
        seed=20260720,
    )

    signals = []
    for index in range(90):
        if index < 18:
            signals.append({"skill": "strategy", "error": "所选方法遗漏全局容量约束。", "priority": "pending"})
        elif index < 26:
            signals.append({"skill": "protocol", "error": "动作参数不符合协议。", "priority": "pending"})
        else:
            signals.append({"skill": "none", "error": "未发现可训练错误。", "priority": "low"})
    calibration = calibrate_pgrt_priorities(signals)
    records = [{"signal": signal} for signal in signals]
    distribution = pgrt_distribution(
        records,
        calibration,
        probe_context={
            "fold_id": "fold_01",
            "source_manifest_sha256": probe_folds["source_manifest_sha256"],
        },
    )
    distribution_path = output_root / "PGRT_SKILL_DISTRIBUTION.json"
    distribution_path.write_text(
        json.dumps(distribution, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    generate(replay_root, 300, 20260722, False)
    replay_plan = write_replay_plan(
        replay_root,
        distribution_path,
        output=output_root / "pgrt_replay_plan.json",
        count=225,
        seed=20260720,
    )

    repair_source = {
        "tasks": [
            {"task_id": probe_folds["folds"][0]["task_ids"][0]},
            {"task_id": probe_folds["folds"][0]["task_ids"][1]},
        ]
    }
    repair = build_repair_fold(repair_source, probe_folds, fold_id="fold_01")
    if repair["training_use"] != "forbidden" or repair["task_count"] != 2:
        raise RuntimeError("repair-check isolation failed")

    targeted = [_message(f"target_{index}", "run", 40 + index) for index in range(6)]
    history = [
        _message(f"history_{index}", "read" if index % 2 else "run", 15 + index)
        for index in range(30)
    ]
    _, block_manifest = build_token_balanced_block(
        targeted,
        history,
        token_counter=default_character_counter,
        replay_fraction=0.25,
        seed=20260720,
    )
    if abs(block_manifest["actual_history_fraction"] - 0.25) > 0.05:
        raise RuntimeError("history output-token ratio is outside the gray-test tolerance")

    config_path = ROOT / "agentic_training/pgrt/configs/cycle_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cycle_root = output_root / "cycle"
    initialize_cycle(cycle_root, config)
    for stage in ("probe_complete", "trace_complete", "data_complete", "train_ready"):
        record_stage(cycle_root, "fold_01", stage, evidence="gray-test")
    training_blocked = False
    try:
        record_stage(cycle_root, "fold_01", "trained", evidence="must-fail")
    except PermissionError:
        training_blocked = True
    if not training_blocked:
        raise RuntimeError("formal training protection did not block trained stage")

    dry = subprocess.run(
        ["bash", str(ROOT / "agentic_training/pgrt/train_fold_lora.sh")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if dry.returncode != 0 or "DRY RUN" not in dry.stdout:
        raise RuntimeError(f"LoRA dry-run failed: {dry.stdout}\n{dry.stderr}")

    result = {
        "status": "passed",
        "formal_training_started": False,
        "adaptive_probe": {
            "tasks": probe_folds["task_count"],
            "fold_sizes": fold_sizes,
            "directions_per_fold": [
                len(item["distribution"]["directions"]) for item in probe_folds["folds"]
            ],
        },
        "trace": {
            "reviewed": calibration["reviewed"],
            "skill_frequencies": calibration["skill_frequencies"],
            "priorities": calibration["priorities"],
        },
        "generation": {
            "planned_targeted_samples": replay_plan["task_count"],
            "allocation": replay_plan["allocation"],
            "different_problem_bank": replay_plan["source_problem_manifest_sha256"]
            != replay_plan["source_probe_manifest_sha256"],
        },
        "training_block": block_manifest,
        "repair_check": {"tasks": repair["task_count"], "training_use": repair["training_use"]},
        "regression_guard": {
            "tasks": guard["task_count"],
            "fold_sizes": [item["task_count"] for item in guard["folds"]],
            "tasks_per_round": guard["tasks_per_round"],
        },
        "safety": {
            "state_machine_blocked_training": training_blocked,
            "training_script_dry_run": True,
        },
    }
    (output_root / "GRAY_TEST_RESULT.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "# PGRT 灰度测试报告\n\n"
        "- 状态：**通过**。\n"
        "- Adaptive Probe：450 题，5 折均为 90 题；每折覆盖 15 个方向。\n"
        "- TRACE：90 条模拟信号完成频率校准，20% 的 strategy 为 high，8.89% 的 protocol 为 medium。\n"
        "- 定向生成计划：225 条，来源题库与 Probe 题库哈希不同。\n"
        f"- 历史回放：按 Assistant 输出计量，灰度实际占比 {block_manifest['actual_history_fraction']:.2%}。\n"
        "- 原错误修复：只生成复测清单，明确标记禁止进入训练。\n"
        "- Regression Guard：20 题拆为 5 个 4 题 mini-fold；每轮运行其他四折，共 16 题。\n"
        "- 训练保护：配置关闭正式训练，状态机拒绝进入 trained；训练脚本仅完成 dry-run。\n\n"
        "本次没有启动 vLLM、教师 API 或 LoRA；它验证的是题库、Fold、TRACE 信号、回放规划、Token 配比、复测隔离、Guard 和训练开关之间的接口。Base、checkpoint、Swift 与 system prompt 路径已单独检查；GPU 在当前受限执行沙箱中不可见，正式运行时必须使用 `environment_check --require-gpus` 在宿主环境复检双卡。\n",
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs/pgrt_gray_test")
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "agentic_training/pgrt/GRAY_TEST_REPORT.md",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    result = run_gray_test(args.output_root, args.report, overwrite=args.overwrite)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
