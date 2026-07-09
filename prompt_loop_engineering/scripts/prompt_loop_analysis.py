#!/usr/bin/env python3
"""Offline prompt-loop-engineering utilities.

This script analyzes a student run trace, computes a generic score, proposes
non task-specific rule improvements, and writes an optimization report.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


Score = Dict[str, Any]


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def load_trace_and_eval(trace_path: Path, eval_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    trace = read_json(trace_path)
    evaluation = read_json(eval_path)
    return trace, evaluation


def flatten_errors(trace: Dict[str, Any], evaluation: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    for err in evaluation.get("errors", []) or []:
        errors.append(str(err))
    for step in trace.get("steps", []) or []:
        run = step.get("run_result", {}) or {}
        stderr = str(run.get("stderr", "") or "")
        stdout = str(run.get("stdout", "") or "")
        ev = step.get("eval_result", {}) or {}
        for err in ev.get("errors", []) or []:
            errors.append(str(err))
        if stderr:
            errors.append(stderr[-1200:])
        if "error" in stdout.lower() or "错误" in stdout:
            errors.append(stdout[-1200:])
    return errors


def last_step(trace: Dict[str, Any]) -> Dict[str, Any]:
    steps = trace.get("steps", []) or []
    return steps[-1] if steps else {}


def metric_quality_points(evaluation: Dict[str, Any]) -> float:
    """Map heterogeneous evaluator outputs to a small generic quality score."""
    forecast = evaluation.get("forecast", {}) or {}
    if finite_number(forecast.get("MAE")) and finite_number(forecast.get("RMSE")):
        mae = max(0.0, float(forecast.get("MAE")))
        mape = float(forecast.get("MAPE", 1.0)) if finite_number(forecast.get("MAPE")) else 1.0
        return 15.0 / (1.0 + mae / 20.0 + max(0.0, mape))

    metrics = evaluation.get("metrics", {}) or {}
    classification_scores = [
        float(metrics[name])
        for name in ("AUC", "F1", "Accuracy")
        if finite_number(metrics.get(name))
    ]
    if classification_scores:
        base = sum(max(0.0, min(1.0, v)) for v in classification_scores) / len(classification_scores)
        logloss = float(metrics.get("LogLoss", 1.0)) if finite_number(metrics.get("LogLoss")) else 1.0
        penalty = 1.0 / (1.0 + max(0.0, logloss) / 2.0)
        return 15.0 * (0.75 * base + 0.25 * penalty)

    optimization = evaluation.get("optimization", {}) or {}
    if finite_number(optimization.get("realized_profit")):
        profit = float(optimization.get("realized_profit"))
        return min(15.0, max(0.0, 8.0 + profit / 5000.0))
    if finite_number(optimization.get("total_expected_value")):
        value = float(optimization.get("total_expected_value"))
        return min(15.0, max(0.0, 6.0 + value / 1000.0))

    routing = evaluation.get("routing", {}) or {}
    if finite_number(routing.get("coverage_rate")):
        coverage = max(0.0, min(1.0, float(routing.get("coverage_rate"))))
        violations = sum(
            float(routing.get(name, 0.0) or 0.0)
            for name in ("capacity_violation_count", "time_window_violation_count", "route_time_violation_count")
        )
        return max(0.0, 15.0 * coverage - 2.0 * violations)

    scheduling = evaluation.get("scheduling", {}) or {}
    if finite_number(scheduling.get("machine_utilization")):
        utilization = max(0.0, min(1.0, float(scheduling.get("machine_utilization"))))
        tardiness = float(scheduling.get("total_tardiness", 0.0) or 0.0)
        conflicts = float(scheduling.get("conflict_count", 0.0) or 0.0)
        setup = float(scheduling.get("setup_violation_count", 0.0) or 0.0)
        return max(0.0, 15.0 * utilization - 0.02 * tardiness - 2.0 * (conflicts + setup))

    return 8.0 if evaluation.get("valid") else 0.0


def compute_score(trace: Dict[str, Any], evaluation: Dict[str, Any]) -> Score:
    steps = trace.get("steps", []) or []
    final_step = last_step(trace)
    final_run = final_step.get("run_result", {}) or {}
    final_returncode = final_run.get("returncode")
    final_errors = [str(e) for e in evaluation.get("errors", []) or []]

    score: Score = {
        "total": 0.0,
        "parts": {},
        "notes": []
    }

    # 1. Execution stability, 20 points.
    exec_points = 0.0
    successful_runs = sum(1 for s in steps if (s.get("run_result", {}) or {}).get("returncode") == 0)
    if final_returncode == 0:
        exec_points += 14.0
    if steps:
        exec_points += min(6.0, 6.0 * successful_runs / max(1, len(steps)))
    score["parts"]["execution"] = round(exec_points, 2)

    # 2. Output contract, 25 points.
    output_points = 25.0
    for err in final_errors:
        lower = err.lower()
        if "missing" in lower and ("forecast" in lower or "order" in lower or "submission" in lower):
            output_points -= 8.0
        if "missing forecast rows" in lower or "no valid forecast rows" in lower:
            output_points -= 10.0
        if "duplicate" in lower or "unknown" in lower or "invalid" in lower:
            output_points -= 5.0
    output_points = max(0.0, output_points)
    score["parts"]["output_contract"] = round(output_points, 2)

    # 3. Hard constraints, 25 points.
    hard_points = 25.0
    for err in final_errors:
        lower = err.lower()
        if "exceeded" in lower or "constraint" in lower or "invalid" in lower:
            hard_points -= 12.0
        if "budget exceeded" in lower or "storage exceeded" in lower:
            hard_points -= 10.0
    hard_points = max(0.0, hard_points)
    score["parts"]["hard_constraints"] = round(hard_points, 2)

    # 4. Metric quality, 15 points.
    metric_points = metric_quality_points(evaluation)
    score["parts"]["metric_quality"] = round(metric_points, 2)

    # 5. Iteration efficiency, 15 points.
    efficiency = 0.0
    if steps:
        if evaluation.get("valid"):
            efficiency = 15.0 * (1.0 - (len(steps) - 1) / max(1, len(steps)))
        else:
            best_valid_file_step = None
            for s in steps:
                ev = s.get("eval_result", {}) or {}
                errs = " ".join(str(e).lower() for e in ev.get("errors", []) or [])
                if "missing submission" not in errs and "missing forecast rows" not in errs:
                    best_valid_file_step = s.get("step")
                    break
            if best_valid_file_step is not None:
                efficiency = 4.0
    score["parts"]["iteration_efficiency"] = round(efficiency, 2)

    total = sum(float(v) for v in score["parts"].values())
    if evaluation.get("valid"):
        score["notes"].append("最终提交通过 evaluator。")
    else:
        score["notes"].append("最终提交未通过 evaluator。")
    score["total"] = round(total, 2)
    return score


FAILURE_PATTERNS = [
    {
        "id": "empty_or_missing_rows",
        "regex": r"missing .* rows|no valid .* rows|Empty DataFrame",
        "category": "output_contract",
        "summary": "提交文件存在但行覆盖不足或为空。",
        "rule": "保底输出不能是空表；应从公开输入中推断需要覆盖的样本、实体、时间或索引，并为每个必要记录生成一行结构合法的结果。",
        "why_general": "任何表格型评测都需要覆盖必要记录，空表无法被有效评分。"
    },
    {
        "id": "hard_constraint_violation",
        "regex": r"exceeded|constraint|invalid nonnegative|violat",
        "category": "optimization",
        "summary": "代码能运行，但最终提交违反硬约束。",
        "rule": "提交前必须运行通用可行性校验；若硬约束失败，应自动缩减或保守化决策变量，直到硬约束满足，再写出提交文件。",
        "why_general": "硬约束失败通常使优化结果不可用。"
    },
    {
        "id": "feature_mismatch",
        "regex": r"feature names should match|not in index|dtype|dtypes|dt accessor|could not convert string to float",
        "category": "data_engineering",
        "summary": "特征工程、列名或数据类型处理不稳定。",
        "rule": "把特征工程写成单独函数，同时处理训练集和待预测/测试集；进入模型前只保留数值特征列，并显式记录列名顺序。",
        "why_general": "表格机器学习任务普遍会因为列名、类型和特征顺序不一致失败。"
    },
    {
        "id": "syntax_or_truncation",
        "regex": r"SyntaxError|was never closed|unterminated|string literal",
        "category": "execution",
        "summary": "生成代码语法错误或被长输出截断。",
        "rule": "优先生成短而完整的代码；报告内容保持简短，避免超长字符串、复杂公式和容易破坏语法的嵌套引号。",
        "why_general": "小模型长代码生成容易截断或引入语法错误。"
    },
    {
        "id": "regression_after_feedback",
        "regex": r"missing .* rows|no valid .* rows|local variable|referenced before assignment",
        "category": "iteration_strategy",
        "summary": "修复一处错误时破坏了上一轮已有的正确产物。",
        "rule": "收到反馈后先判断上一轮哪些输出已经结构正确；下一轮应最小修改失败模块，并保留已通过的文件生成逻辑。",
        "why_general": "多轮自修复时，保持已有正确部分比全量重写更稳定。"
    }
]


TASK_SPECIFIC_BLOCKLIST = [
    r"SKU\d+_\d+",
    r"\bLAO_\d+\b",
    r"future_truth",
    r"benchmark/private",
    r"true_sales_qty"
]


def passes_anti_cheat(rule_text: str) -> Tuple[bool, List[str]]:
    hits = []
    for pattern in TASK_SPECIFIC_BLOCKLIST:
        if re.search(pattern, rule_text, flags=re.I):
            hits.append(pattern)
    return (len(hits) == 0), hits


def analyze_failures(trace: Dict[str, Any], evaluation: Dict[str, Any], rule_bank: Dict[str, Any]) -> Dict[str, Any]:
    errors = "\n".join(flatten_errors(trace, evaluation))
    existing_ids = {rule.get("id") for rule in rule_bank.get("rules", [])}
    matched = []
    proposed_rules = []

    for pattern in FAILURE_PATTERNS:
        if re.search(pattern["regex"], errors, flags=re.I | re.S):
            matched.append({
                "id": pattern["id"],
                "category": pattern["category"],
                "summary": pattern["summary"]
            })
            candidate_id = "auto_" + pattern["id"]
            if candidate_id not in existing_ids:
                ok, hits = passes_anti_cheat(pattern["rule"])
                proposed_rules.append({
                    "id": candidate_id,
                    "status": "candidate" if ok else "rejected",
                    "priority": 70,
                    "category": pattern["category"],
                    "rule": pattern["rule"],
                    "why_general": pattern["why_general"],
                    "anti_cheat_passed": ok,
                    "anti_cheat_hits": hits
                })

    return {
        "matched_failure_patterns": matched,
        "proposed_rules": proposed_rules,
        "teacher_notes": build_teacher_notes(trace, evaluation, matched)
    }


def build_teacher_notes(trace: Dict[str, Any], evaluation: Dict[str, Any], matched: List[Dict[str, Any]]) -> List[str]:
    notes = []
    steps = trace.get("steps", []) or []
    final_step = last_step(trace)
    if steps:
        notes.append(f"本轮共执行 {len(steps)} 个学生修复步骤。")
    if final_step:
        rc = (final_step.get("run_result", {}) or {}).get("returncode")
        notes.append(f"最终代码 returncode={rc}。")
    if evaluation.get("valid"):
        notes.append("最终 evaluator 通过。")
    else:
        notes.append("最终 evaluator 未通过。")
    if matched:
        notes.append("主要失败模式：" + "、".join(m["summary"] for m in matched))
    return notes


def compile_prompt(rule_bank: Dict[str, Any]) -> str:
    rules = [r for r in rule_bank.get("rules", []) if r.get("status") == "active"]
    rules.sort(key=lambda r: int(r.get("priority", 0)), reverse=True)
    lines = ["通用解题技能规则：", ""]
    for idx, rule in enumerate(rules, 1):
        lines.append(f"{idx}. {rule['rule']}")
    return "\n".join(lines)


def render_report(trace: Dict[str, Any], evaluation: Dict[str, Any], score: Score, analysis: Dict[str, Any]) -> str:
    lines = [
        "# Prompt Loop Engineering 优化过程报告",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 本轮结论",
        "",
        f"- 最终是否通过：{bool(evaluation.get('valid'))}",
        f"- 综合分数：{score['total']} / 100",
        f"- 最终错误：{'; '.join(str(e) for e in evaluation.get('errors', []) or []) or '无'}",
        "",
        "## 分项得分",
        ""
    ]
    for name, value in score.get("parts", {}).items():
        lines.append(f"- {name}: {value}")
    lines.extend(["", "## 失败模式", ""])
    for item in analysis.get("matched_failure_patterns", []):
        lines.append(f"- {item['category']}: {item['summary']}")
    if not analysis.get("matched_failure_patterns"):
        lines.append("- 未匹配到已知失败模式。")
    lines.extend(["", "## 老师观察", ""])
    for note in analysis.get("teacher_notes", []):
        lines.append(f"- {note}")
    lines.extend(["", "## 候选通用规则", ""])
    proposals = analysis.get("proposed_rules", [])
    if proposals:
        for rule in proposals:
            status = "通过防作弊检查" if rule.get("anti_cheat_passed") else "未通过防作弊检查"
            lines.append(f"- `{rule['id']}` [{status}]：{rule['rule']}")
            lines.append(f"  通用性说明：{rule['why_general']}")
    else:
        lines.append("- 本轮没有新增候选规则，可能是规则库已覆盖这些失败模式。")
    lines.extend([
        "",
        "## 下一轮建议",
        "",
        "- 优先启用覆盖输出契约、非空保底、硬约束自检、最小修改反馈的通用规则。",
        "- 保持规则通用，不写入任何当前任务专属字段公式、实体名或隐藏评测信息。",
        "- 比较下一轮综合分数，而不是只看单个预测指标。"
    ])
    return "\n".join(lines)


def merge_candidate_rules(rule_bank: Dict[str, Any], analysis: Dict[str, Any], max_new: int = 3) -> Dict[str, Any]:
    merged = json.loads(json.dumps(rule_bank, ensure_ascii=False))
    existing_ids = {rule.get("id") for rule in merged.get("rules", [])}
    added = 0
    for proposal in analysis.get("proposed_rules", []):
        if added >= max_new:
            break
        if not proposal.get("anti_cheat_passed"):
            continue
        if proposal["id"] in existing_ids:
            continue
        new_rule = dict(proposal)
        new_rule["status"] = "active"
        new_rule.pop("anti_cheat_passed", None)
        new_rule.pop("anti_cheat_hits", None)
        merged.setdefault("rules", []).append(new_rule)
        existing_ids.add(proposal["id"])
        added += 1
    merged["version"] = int(merged.get("version", 1)) + (1 if added else 0)
    return merged


def cmd_analyze(args: argparse.Namespace) -> None:
    trace, evaluation = load_trace_and_eval(Path(args.trace), Path(args.evaluation))
    rule_bank = read_json(Path(args.rule_bank))
    out_dir = Path(args.out_dir)
    score = compute_score(trace, evaluation)
    analysis = analyze_failures(trace, evaluation, rule_bank)
    report = render_report(trace, evaluation, score, analysis)
    write_json(out_dir / "score.json", score)
    write_json(out_dir / "analysis.json", analysis)
    write_text(out_dir / "OPTIMIZATION_REPORT.md", report)
    if args.write_next_rule_bank:
        merged = merge_candidate_rules(rule_bank, analysis, max_new=args.max_new_rules)
        write_json(out_dir / "rule_bank.next.json", merged)
    print(json.dumps({
        "out_dir": str(out_dir),
        "score": score,
        "final_valid": bool(evaluation.get("valid")),
        "matched_patterns": [m["id"] for m in analysis.get("matched_failure_patterns", [])]
    }, ensure_ascii=False, indent=2))


def cmd_compile_prompt(args: argparse.Namespace) -> None:
    rule_bank = read_json(Path(args.rule_bank))
    write_text(Path(args.out), compile_prompt(rule_bank))
    print(str(args.out))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prompt loop engineering analysis tools")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze")
    analyze.add_argument("--trace", required=True)
    analyze.add_argument("--evaluation", required=True)
    analyze.add_argument("--rule-bank", required=True)
    analyze.add_argument("--out-dir", required=True)
    analyze.add_argument("--write-next-rule-bank", action="store_true")
    analyze.add_argument("--max-new-rules", type=int, default=3)
    analyze.set_defaults(func=cmd_analyze)

    compile_prompt_cmd = sub.add_parser("compile-prompt")
    compile_prompt_cmd.add_argument("--rule-bank", required=True)
    compile_prompt_cmd.add_argument("--out", required=True)
    compile_prompt_cmd.set_defaults(func=cmd_compile_prompt)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
