#!/usr/bin/env python3
"""Write a compact, restart-safe SFT3 pipeline status report."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORT = ROOT / "reports/PIPELINE_STATUS.md"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    selected = list((DATA / "selected_rollouts").glob("*.json")) if (DATA / "selected_rollouts").exists() else []
    reviews = list((DATA / "teacher_reviews").glob("*.json")) if (DATA / "teacher_reviews").exists() else []
    corrected = list((DATA / "corrected_trajectories").glob("*.json")) if (DATA / "corrected_trajectories").exists() else []
    terminals = Counter(load(path).get("terminal_status", "unknown") for path in selected)
    accepted = sum(load(path).get("quality_gate", {}).get("passed", False) for path in corrected)
    dataset = load(DATA / "dataset/MANIFEST.json") if (DATA / "dataset/MANIFEST.json").is_file() else None
    lines = [
        "# SFT3 Targeted Pipeline 状态",
        "",
        f"- 更新时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- 学生 rollout 已完成任务：{len(selected)} / 600",
        f"- 学生终止状态：{dict(terminals)}",
        f"- Luna 已审校：{len(reviews)} / 600",
        f"- 本地重放通过：{accepted}",
        f"- 数据集：{dataset['sample_count'] if dataset else '尚未构建'}",
        "",
        "数据源固定为 checkpoint-468 的真实轨迹；Luna 只接收公开题面、学生动作和真实观测，不接收隔离 verifier、隐藏答案或 Benchmark 数据。",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
