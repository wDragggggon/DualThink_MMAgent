#!/usr/bin/env python3
"""Generate a deterministic local report from objective benchmark scores."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()

    summary = read_json(args.run_root / "EVALUATION_SUMMARY.json")
    scores = read_jsonl(args.run_root / "task_scores.jsonl")
    checkpoint_file = args.run_root / "SELECTED_CHECKPOINT.txt"
    checkpoint = checkpoint_file.read_text(encoding="utf-8").strip() if checkpoint_file.is_file() else "unknown"
    findings = Counter(item for row in scores for item in row.get("findings", []))
    lowest = sorted(scores, key=lambda row: row["objective_total"])[:15]

    lines = [
        "# 本地客观评估报告",
        "",
        f"- Checkpoint：`{checkpoint}`",
        f"- 任务数：{summary['task_count']}",
        f"- 私有验证通过率：{summary['private_pass_rate']:.3f}%",
        f"- 客观平均分：{summary['mean_objective_score_90']:.3f}/90",
        "- 语义评分：本次未启用，未向外部模型发送题目、轨迹或代码。",
        "",
        "## 分难度结果",
        "",
        "| 难度 | 题数 | 私有验证通过率 | 客观平均分 / 90 |",
        "|---|---:|---:|---:|",
    ]
    for level in ("easy", "normal", "hard"):
        row = summary["by_difficulty"][level]
        lines.append(
            f"| {level} | {row['tasks']} | {row['private_pass_rate']:.3f}% | {row['mean_objective_score_90']:.3f} |"
        )

    labels = {"outcome": "结果正确性", "trajectory": "轨迹决策", "tools": "工具调用", "code": "代码质量", "report": "报告证据"}
    maxima = {"outcome": 35, "trajectory": 15, "tools": 15, "code": 15, "report": 10}
    lines.extend(["", "## 维度均分", "", "| 维度 | 均分 | 满分 |", "|---|---:|---:|"])
    for key, value in summary["mean_dimensions"].items():
        lines.append(f"| {labels[key]} | {value:.3f} | {maxima[key]} |")

    lines.extend(["", "## 高频问题", ""])
    if findings:
        lines.extend(f"- {text}：{count} 题" for text, count in findings.most_common(12))
    else:
        lines.append("- 未记录共性问题。")

    lines.extend(["", "## 最低分任务", "", "| 任务 | 难度 | 算法族 | 客观分 / 90 |", "|---|---|---|---:|"])
    for row in lowest:
        lines.append(f"| {row['task_id']} | {row['difficulty']} | {row['family']} | {row['objective_total']:.3f} |")

    lines.extend([
        "",
        "## 说明",
        "",
        "本报告只汇总可程序化复核的结果、轨迹、工具调用、代码和报告证据。语义复核为独立可选阶段，不影响本地客观分。",
        "",
    ])
    output = args.run_root / "OBJECTIVE_EVALUATION_REPORT.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
