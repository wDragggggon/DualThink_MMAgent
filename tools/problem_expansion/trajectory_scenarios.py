"""Private trajectory-scenario planning for warm-up and PGRT data generation.

The plan produced here is generation metadata.  It must never be copied into
the public task statement or the model-visible workspace.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PROBE_FAMILIES = {
    "binary_classification",
    "multiclass_classification",
    "tabular_regression",
    "regularized_linear_model",
    "knn_classification",
    "svm_classification",
    "gradient_boosting_regression",
    "isolation_anomaly",
    "feature_selection_cv",
    "time_series_forecasting",
    "exponential_smoothing",
    "autoregressive_forecast",
    "trend_seasonal_regression",
    "change_point_detection",
    "rolling_anomaly",
    "volatility_forecast",
    "cosine_text_retrieval",
    "document_similarity",
    "keyword_frequency",
    "text_deduplication",
    "text_topic_classification",
    "naive_bayes_text",
    "ngram_language_score",
    "outlier_zscore",
    "pca_variance",
    "confidence_interval",
    "hypothesis_test",
    "bootstrap_interval",
    "fft_dominant_frequency",
    "autocorrelation_signal",
    "peak_detection",
    "snr_estimation",
}


CONSTRAINT_DIRECTIONS = {
    "graph_network",
    "combinatorial_optimization",
    "scheduling_resource",
    "operations_planning",
    "ode_control",
    "computational_geometry",
}


BASE_SCENARIOS: dict[str, dict[str, Any]] = {
    "direct_code": {
        "name": "直接实现与执行",
        "focus": "code",
        "description": "题面和公开参数足以确定实现，重点是写出紧凑主程序并真实运行。",
        "evidence_targets": [
            "代码读取完整公开输入并生成规定产物",
            "至少一次真实主程序运行",
            "运行反馈影响后续结束判断",
        ],
        "suggested_turn_budget": 5,
    },
    "structure_read": {
        "name": "结构理解后实现",
        "focus": "read",
        "description": "输入编码或多表关系会影响解析方式，需要先观察必要文件，再实现求解。",
        "evidence_targets": [
            "read 只用于确认会影响实现的字段、编码或关系",
            "读取证据被后续代码实际使用",
            "不连续重复读取相同文件",
        ],
        "suggested_turn_budget": 6,
    },
    "analysis_probe": {
        "name": "短分析程序驱动决策",
        "focus": "analysis",
        "description": "算法或参数取决于完整数据分布，先运行短分析程序获得紧凑证据，再写主程序。",
        "evidence_targets": [
            "分析程序只输出影响决策的紧凑统计",
            "统计结果明确改变算法、预处理或参数选择",
            "分析代码与最终求解代码职责分离",
        ],
        "suggested_turn_budget": 8,
    },
    "constraint_code": {
        "name": "约束感知实现",
        "focus": "code",
        "description": "重点实现公开可行性约束，并让结果包含必要的残差、目标值或可行性证据。",
        "evidence_targets": [
            "代码显式维护题面公开硬约束",
            "输出包含可计算的质量或可行性指标",
            "程序成功不被等同于约束必然满足",
        ],
        "suggested_turn_budget": 7,
    },
    "evidence_report": {
        "name": "执行证据驱动报告",
        "focus": "report",
        "description": "重点在成功运行和公开检查之后，用真实证据生成简洁中文报告。",
        "evidence_targets": [
            "报告只引用题面、代码和真实运行反馈中的事实",
            "运行前不写最终结论",
            "不宣称未发生的检查或验证",
        ],
        "suggested_turn_budget": 5,
    },
}


TRACE_SCENARIOS: dict[str, dict[str, Any]] = {
    "protocol": {
        "id": "protocol_recovery",
        "name": "协议格式恢复",
        "focus": "protocol",
        "description": "基于真实 Schema 失败生成最小协议纠正样本。",
    },
    "debugging": {
        "id": "real_code_repair",
        "name": "真实代码错误修复",
        "focus": "repair",
        "description": "保留真实 stderr，完成错误定位、最小修改和复跑闭环。",
    },
    "workflow": {
        "id": "stalled_action_recovery",
        "name": "停滞动作恢复",
        "focus": "read",
        "description": "基于真实重复动作轨迹，训练模型从已有证据转向有效的 write 或 run。",
    },
    "implementation": {
        "id": "minimal_code_repair",
        "name": "最小代码修复",
        "focus": "repair",
        "description": "根据真实代码错误生成短小、可复跑的修复样本。",
    },
    "completion": {
        "id": "artifact_contract_repair",
        "name": "验证与完成",
        "focus": "report",
        "description": "根据真实执行证据补全公开检查、结果文件、中文报告和结束动作。",
    },
}


COMMON_GENERATION_RULES = [
    "轨迹必须使用当前任务的真实公开输入和真实环境反馈。",
    "不预设固定动作序列；只在当前证据确有需要时选择 read 或短分析程序。",
    "代码规模应贴近 4B 模型可稳定生成和修正的单脚本任务。",
    "只使用题面公开信息和当前环境反馈，不引入题面以外的判定信息。",
    "最终中文报告只能在真实运行和公开检查之后形成。",
]

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2, "pending": 3, "exclude": 4}


def _stable_number(*parts: object) -> int:
    import hashlib

    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def applicable_base_scenarios(entry: dict[str, Any]) -> list[str]:
    """Return task-intrinsic focuses without prescribing an action sequence."""
    candidates = ["direct_code", "evidence_report"]
    if entry.get("schema") in {"relational_split", "long_table", "json_payload"}:
        candidates.append("structure_read")
    if entry.get("family") in PROBE_FAMILIES:
        candidates.append("analysis_probe")
    if entry.get("direction") in CONSTRAINT_DIRECTIONS:
        candidates.append("constraint_code")
    return candidates


def choose_base_scenario(entry: dict[str, Any], seed: int) -> dict[str, Any]:
    candidates = applicable_base_scenarios(entry)
    index = _stable_number(
        seed,
        entry.get("problem_id"),
        entry.get("combination_signature"),
        "trajectory_scenario",
    ) % len(candidates)
    scenario_id = candidates[index]
    scenario = dict(BASE_SCENARIOS[scenario_id])
    scenario["id"] = scenario_id
    scenario["source"] = "task_intrinsic"
    scenario["synthetic_failure"] = False
    return scenario


def _trace_scenario(signal: dict[str, Any]) -> dict[str, Any] | None:
    if not signal.get("eligible") or signal.get("priority") in {"exclude", "pending"}:
        return None
    template = TRACE_SCENARIOS.get(str(signal.get("bucket")))
    if template is None:
        return None
    scenario = dict(template)
    scenario.update({
        "source": "trace_observed_failure",
        "synthetic_failure": False,
        "suggested_turn_budget": 8,
        "evidence_targets": [
            "保留导致该失败的必要原始环境证据",
            "纠正动作必须针对已观测根因",
            "修复后必须执行最小复跑验证",
        ],
    })
    return scenario


def load_trace_reports(root: Path | None) -> dict[str, dict[str, Any]]:
    """Load the newest eligible TRACE report per task."""
    if root is None or not root.exists():
        return {}
    reports: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("TRACE_EVALUATION.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        task_id = str(report.get("task_id", ""))
        if not task_id or not isinstance(report.get("replay_signal"), dict):
            continue
        previous = reports.get(task_id)
        if previous is None or str(report.get("evaluated_at", "")) >= str(previous.get("evaluated_at", "")):
            reports[task_id] = report
    return reports


def build_trajectory_plan(
    entries: Iterable[dict[str, Any]],
    seed: int,
    *,
    trace_reports: dict[str, dict[str, Any]] | None = None,
    requested_scenario: str | None = None,
    count: int | None = None,
    split: str | None = None,
) -> list[dict[str, Any]]:
    if requested_scenario is not None and requested_scenario not in {*BASE_SCENARIOS, "trace"}:
        raise ValueError(f"unknown trajectory scenario: {requested_scenario}")
    if count is not None and count <= 0:
        raise ValueError("trajectory count must be positive")
    if split not in {None, "train", "valid"}:
        raise ValueError("trajectory split must be train or valid")
    reports = trace_reports or {}
    plans: list[dict[str, Any]] = []
    for entry in entries:
        if split is not None and entry.get("split") != split:
            continue
        task_id = str(entry["problem_id"])
        trace_report = reports.get(task_id)
        trace_signal = trace_report.get("replay_signal", {}) if trace_report else {}
        observed_scenario = _trace_scenario(trace_signal)
        if requested_scenario == "trace":
            if observed_scenario is None:
                continue
            scenario = observed_scenario
        elif requested_scenario is not None:
            if requested_scenario not in applicable_base_scenarios(entry):
                continue
            scenario = dict(BASE_SCENARIOS[requested_scenario])
            scenario.update({
                "id": requested_scenario,
                "source": "task_intrinsic",
                "synthetic_failure": False,
            })
        else:
            scenario = observed_scenario or choose_base_scenario(entry, seed)
        item: dict[str, Any] = {
            "plan_id": f"{task_id}_{scenario['id']}",
            "task_id": task_id,
            "split": entry.get("split", "train"),
            "direction": entry.get("direction"),
            "family": entry.get("family"),
            "schema": entry.get("schema"),
            "scenario": scenario,
            "generation_rules": list(COMMON_GENERATION_RULES),
        }
        if scenario["source"] == "trace_observed_failure":
            item["trace_signal"] = {
                "eligible": bool(trace_signal.get("eligible")),
                "bucket": trace_signal.get("bucket"),
                "priority": trace_signal.get("priority"),
                "sample_type": trace_signal.get("sample_type"),
            }
        plans.append(item)
    if count is not None and len(plans) > count:
        plans = sorted(
            plans,
            key=lambda item: (
                PRIORITY_ORDER.get(item.get("trace_signal", {}).get("priority", "low"), 2),
                _stable_number(seed, item["plan_id"], "targeted_selection"),
            ),
        )[:count]
        plans.sort(key=lambda item: item["task_id"])
    return plans


def write_trajectory_plan(
    root: Path,
    entries: list[dict[str, Any]],
    seed: int,
    *,
    trace_root: Path | None = None,
    requested_scenario: str | None = None,
    count: int | None = None,
    split: str | None = None,
    output_name: str = "trajectory_plan.jsonl",
) -> dict[str, Any]:
    reports = load_trace_reports(trace_root)
    plans = build_trajectory_plan(
        entries,
        seed,
        trace_reports=reports,
        requested_scenario=requested_scenario,
        count=count,
        split=split,
    )
    if not output_name.endswith(".jsonl") or Path(output_name).name != output_name:
        raise ValueError("trajectory output name must be a plain .jsonl filename")
    plan_path = root / output_name
    with plan_path.open("w", encoding="utf-8") as stream:
        for item in plans:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    scenarios = Counter(item["scenario"]["id"] for item in plans)
    focuses = Counter(item["scenario"]["focus"] for item in plans)
    sources = Counter(item["scenario"]["source"] for item in plans)
    summary = {
        "version": "1.0",
        "plan_count": len(plans),
        "scenario_counts": dict(sorted(scenarios.items())),
        "focus_counts": dict(sorted(focuses.items())),
        "source_counts": dict(sorted(sources.items())),
        "trace_report_count": len(reports),
        "public_task_files_modified": False,
    }
    summary_name = (
        "TRAJECTORY_PLAN_SUMMARY.json"
        if output_name == "trajectory_plan.jsonl"
        else f"{Path(output_name).stem}_summary.json"
    )
    (root / summary_name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
