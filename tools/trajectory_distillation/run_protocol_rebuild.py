#!/usr/bin/env python3
"""Orchestrate replay, GPT-5.4 refinement, selective rerun and dataset build."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path


def now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def status(path: Path, stage: str, detail: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# GPT-5.4 Protocol Data Rebuild\n\n"
        f"- Updated: {now()}\n- Stage: `{stage}`\n- Detail: {detail}\n",
        encoding="utf-8",
    )


def run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/gpt54_protocol_rebuild_v2"))
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--replay-concurrency", type=int, default=8)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    root = (repo / args.root).resolve() if not args.root.is_absolute() else args.root.resolve()
    live = root / "LIVE_STATUS.md"
    replay_summary = root / "replay_summary.json"
    if not replay_summary.is_file():
        status(live, "action_replay", "开始在清洁题面和新版硬约束门禁下重放 600 条旧轨迹。")
        run([
            "python3", "tools/trajectory_distillation/replay_clean_actions.py",
            "--output-root", str(root),
            "--sandbox", "process", "--allow-unsafe-process",
            "--concurrency", str(args.replay_concurrency),
        ], repo)

    replay = json.loads(replay_summary.read_text(encoding="utf-8"))
    status(live, "reason_refinement", f"可直接重放 {replay['accepted']} 条，开始 GPT-5.4 reason 精炼。")
    run([
        "python3", "tools/trajectory_distillation/refine_replayed_reasons.py",
        "--replay-root", str(root),
        "--sandbox", "process", "--allow-unsafe-process",
        "--concurrency", str(args.concurrency),
    ], repo)

    refinement = json.loads((root / "refinement_summary.json").read_text(encoding="utf-8"))
    rerun = sorted(set(replay["rerun_task_ids"]) | set(refinement["rerun_task_ids"]))
    rerun_path = root / "rerun_tasks.txt"
    rerun_path.write_text("\n".join(rerun) + ("\n" if rerun else ""), encoding="utf-8")
    if rerun:
        status(live, "fresh_rollout", f"{len(rerun)} 条轨迹需要 GPT-5.4 在清洁任务上重新求解。")
        run([
            "python3", "tools/teacher_rollout/gpt54_harness_rollout.py",
            "--run-root", str(root / "fresh_rollout"),
            "--task-list", str(rerun_path),
            "--model", "gpt-5.4", "--reasoning-effort", "medium",
            "--concurrency", str(args.concurrency), "--max-turns", "18",
            "--sandbox", "process", "--allow-unsafe-process",
            "--call-retries", "5", "--schema-retries", "3",
            "--max-attempts", "0", "--retry-delay", "10",
        ], repo)

    status(live, "report_translation", "将英文为主的最终报告忠实转换为中文，并逐条缓存。")
    run([
        "python3", "tools/trajectory_distillation/translate_finish_reports.py",
        "--refined-dir", str(root / "refined"),
        "--fresh-dir", str(root / "fresh_rollout" / "trajectories"),
        "--output-dir", str(root / "finish_report_translation"),
        "--output", str(root / "finish_report_zh.json"),
        "--concurrency", str(args.concurrency),
    ], repo)

    status(live, "dataset_build", "合并精炼重放与重新求解轨迹，并执行输入污染和格式审计。")
    run([
        "python3", "tools/trajectory_distillation/build_protocol_dataset.py",
        "--refined-dir", str(root / "refined"),
        "--fresh-dir", str(root / "fresh_rollout" / "trajectories"),
        "--finish-translations", str(root / "finish_report_zh.json"),
        "--output-root", "agentic_training/data/protocol_warmup_v1",
        "--overwrite",
    ], repo)
    status(
        live, "completed",
        "Protocol Warm-up V1 数据已生成：agentic_training/data/protocol_warmup_v1。",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
