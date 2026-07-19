"""Chinese TRACE reports and batch summaries."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .skills import SKILL_BUCKETS


DIMENSION_LABELS = {
    "protocol": "协议与 Schema",
    "completion": "任务闭环",
    "execution": "真实执行",
    "debugging": "错误诊断与修复",
    "tool_use": "工具与状态转换",
    "code_quality": "代码质量",
    "evidence_integrity": "证据与报告一致性",
}

SEVERITY_LABELS = {
    "critical": "致命",
    "high": "高",
    "medium": "中",
    "low": "低",
    "info": "信息",
}


def render_markdown(report: dict[str, Any]) -> str:
    gates = report["gates"]
    scores = report["scores"]
    evidence = report["evidence"]
    lines = [
        "# TRACE 评估报告",
        "",
        f"- 任务：`{report['task_id'] or 'unknown'}`",
        f"- 轨迹：`{report['trajectory_id'] or 'unknown'}`",
        f"- 终止状态：`{evidence['terminal_status']}`",
        f"- 客观总分：**{scores['objective_total']:.3f} / 100**",
        f"- 任务质量门：**{'PASS' if gates['quality_passed'] else 'FAIL'}**",
        "",
        "## 硬门结果",
        "",
        "| 检查 | 结果 |",
        "|---|---|",
        f"| 协议合法 | {'通过' if gates['protocol_valid'] else '未通过'} |",
        f"| 正常结束 | {'通过' if gates['terminal_completed'] else '未通过'} |",
        f"| 必需产物齐全 | {'通过' if gates['required_artifacts'] else '未通过'} |",
        f"| 公开输出检查 | {'通过' if gates['public_validation'] else '未通过'} |",
        f"| 物料完整性 | {'通过' if gates['integrity_clean'] else '未通过'} |",
        "",
        "## 分维度评分",
        "",
        "| 维度 | 分数 |",
        "|---|---:|",
    ]
    for key, label in DIMENSION_LABELS.items():
        lines.append(f"| {label} | {scores[key]:.3f} / 100 |")

    lines.extend(["", "## 失败链", ""])
    if report["failure_chain"]:
        for item in report["failure_chain"]:
            lines.append(
                f"- 第 {item['turn_id']} 轮 · `{item['event']}`：{item.get('evidence', '')}"
            )
    else:
        lines.append("- 未提取到确定性失败链。")

    lines.extend(["", "## 根因诊断", ""])
    if report["root_causes"]:
        for index, item in enumerate(report["root_causes"], 1):
            turns = ", ".join(map(str, item["evidence_turns"])) or "无特定轮次"
            lines.extend([
                f"### {index}. {item['summary']}",
                "",
                f"- 类型：`{item['id']}`",
                f"- 归属：`{item['owner']}`；阶段：`{item['stage']}`；严重度：{SEVERITY_LABELS[item['severity']]}",
                f"- 证据轮次：{turns}；置信度：{item['confidence']:.2f}",
                f"- 建议：{item['remediation']}",
                "",
            ])
    else:
        lines.append("- 未发现需要归因的中高严重度问题。")

    lines.extend(["## 轨迹统计", ""])
    lines.extend([
        f"- 总轮数：{evidence['turns']}",
        f"- 动作分布：`{evidence['action_counts']}`",
        f"- 成功运行：{len(evidence['successful_run_turns'])} 次",
        f"- 失败运行：{len(evidence['failed_runs'])} 次",
        f"- 最大连续重复动作：{evidence['max_repeat_streak']} 次",
        "",
        "## PGRT 回放信号",
        "",
        "```json",
    ])
    import json
    lines.append(json.dumps(report["replay_signal"], ensure_ascii=False, indent=2))
    lines.extend(["```", ""])

    semantic = report.get("semantic_review")
    if semantic:
        lines.extend(["## 可选语义审查", ""])
        for key, item in semantic["dimensions"].items():
            lines.append(f"- `{key}`：{item['score']:.2f}/5；{item['reason']}")
        lines.extend(["", semantic["summary"], ""])
    else:
        lines.extend([
            "## 语义审查",
            "",
            "本次未启用语义 Judge；报告中的事实、评分和根因均由本地确定性证据生成。",
            "",
        ])
    return "\n".join(lines)


def batch_summary(
    reports: list[dict[str, Any]],
    failures: list[dict[str, str]],
    priority_calibration: dict[str, Any] | None = None,
    probe_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scores = [item["scores"]["objective_total"] for item in reports]
    root_counts = Counter(root["id"] for report in reports for root in report["root_causes"])
    bucket_counts = Counter(report["replay_signal"]["bucket"] for report in reports)
    complete_bucket_counts = {
        bucket: bucket_counts.get(bucket, 0)
        for bucket in [*SKILL_BUCKETS, "clean_success", "other_failure"]
    }
    return {
        "evaluated": len(reports),
        "failed_to_evaluate": len(failures),
        "quality_passed": sum(report["gates"]["quality_passed"] for report in reports),
        "mean_objective_score": round(sum(scores) / len(scores), 3) if scores else 0.0,
        "root_cause_counts": dict(root_counts.most_common()),
        "replay_bucket_counts": complete_bucket_counts,
        "priority_calibration": priority_calibration or {},
        "probe_context": probe_context or {},
        "errors": failures,
    }


def render_batch_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# TRACE 批量评估摘要",
        "",
        f"- 成功评估：{summary['evaluated']}",
        f"- 评估失败：{summary['failed_to_evaluate']}",
        f"- 质量门通过：{summary['quality_passed']}",
        f"- 客观均分：{summary['mean_objective_score']:.3f} / 100",
        "",
        "## 根因分布",
        "",
    ]
    lines.extend(
        f"- `{key}`：{value}" for key, value in summary["root_cause_counts"].items()
    )
    if not summary["root_cause_counts"]:
        lines.append("- 无。")
    lines.extend(["", "## PGRT 回放桶", ""])
    lines.extend(
        f"- `{key}`：{value}" for key, value in summary["replay_bucket_counts"].items()
    )
    calibration = summary.get("priority_calibration", {})
    if calibration:
        lines.extend(["", "## PGRT 优先级校准", ""])
        rates = calibration.get("failure_bucket_rates", {})
        priorities = calibration.get("failure_bucket_priorities", {})
        for bucket, rate in rates.items():
            lines.append(
                f"- `{bucket}`：错误比例 {rate:.2%}，优先级 `{priorities.get(bucket, 'low')}`"
            )
    return "\n".join(lines) + "\n"
