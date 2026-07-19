"""Failure-chain construction, root-cause attribution and PGRT signals."""

from __future__ import annotations

from typing import Any

from .skills import route_skill_bucket


SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def _finding(
    identifier: str,
    owner: str,
    stage: str,
    severity: str,
    summary: str,
    turns: list[int] | None = None,
    details: str = "",
) -> dict[str, Any]:
    return {
        "id": identifier,
        "owner": owner,
        "stage": stage,
        "severity": severity,
        "summary": summary,
        "evidence_turns": sorted(set(turns or [])),
        "details": details,
    }


def diagnose(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    chain: list[dict[str, Any]] = []
    quality = evidence["quality_gate"]

    if evidence["schema_errors"] or evidence["invalid_attempt_count"]:
        turns = [item["turn_id"] for item in evidence["schema_errors"]]
        findings.append(_finding(
            "protocol.schema_invalid",
            "model",
            "protocol",
            "high",
            "模型输出出现 Schema 或协议错误。",
            turns,
            f"schema_errors={len(evidence['schema_errors'])}, invalid_attempts={evidence['invalid_attempt_count']}",
        ))

    unrecovered: list[dict[str, Any]] = []
    for failure in evidence["failed_runs"]:
        chain.append({
            "turn_id": failure["turn_id"],
            "stage": "execution",
            "event": "run_failed",
            "evidence": failure["digest"],
        })
        if failure["recovered"]:
            chain.append({
                "turn_id": failure["verification_turn"],
                "stage": "debugging",
                "event": "failure_recovered",
                "evidence": f"修复动作位于第 {failure['repair_turn']} 轮，随后复跑成功。",
            })
        else:
            unrecovered.append(failure)

    if unrecovered:
        turns = [item["turn_id"] for item in unrecovered]
        turns.extend(item["repair_turn"] for item in unrecovered if item["repair_turn"] is not None)
        findings.append(_finding(
            "debugging.unrecovered_run_failure",
            "model",
            "debugging",
            "high",
            f"{len(unrecovered)} 次运行错误未形成“修改后复跑成功”的闭环。",
            turns,
            "；".join(item["digest"] for item in unrecovered[:5]),
        ))

    mismatches = evidence["diagnosis_mismatches"]
    if mismatches:
        source_turns = [item["source_turn"] for item in mismatches]
        diagnosis_turns = [item["turn_id"] for item in mismatches]
        pairs = sorted({
            f"{item['expected_error_type']} -> {item['asserted_error_type']}"
            for item in mismatches
        })
        findings.append(_finding(
            "debugging.error_misdiagnosis",
            "model",
            "debugging",
            "high",
            f"模型连续 {len(mismatches)} 次对环境错误作出与真实异常不一致的解释。",
            source_turns + diagnosis_turns,
            "；".join(pairs),
        ))
    for mismatch in mismatches:
        chain.append({
            "turn_id": mismatch["turn_id"],
            "stage": "debugging",
            "event": "error_misdiagnosed",
            "evidence": f"{mismatch['expected_error_type']} -> {mismatch['asserted_error_type']}",
        })

    for group in evidence["repeat_groups"]:
        severity = "high" if group["count"] >= 4 else "medium"
        findings.append(_finding(
            "tool.repeated_action_loop",
            "model",
            "workflow",
            severity,
            f"连续 {group['count']} 轮选择相同的 {group['action_type']} 动作，没有缩小目标差距。",
            group["turns"],
        ))
        chain.append({
            "turn_id": group["turns"][0],
            "stage": "workflow",
            "event": "repeated_action_loop",
            "evidence": f"{group['action_type']} repeated {group['count']} times",
        })

    if evidence["terminal_status"] in {"max_turns", "no_progress"}:
        findings.append(_finding(
            "runtime.progress_exhausted",
            "runtime",
            "progress_control",
            "medium",
            f"会话以 {evidence['terminal_status']} 结束，Runtime 未能帮助轨迹恢复到有效进展。",
            [],
        ))

    if not quality["required_artifacts"]:
        findings.append(_finding(
            "artifact.required_output_missing",
            "model",
            "completion",
            "critical",
            "题目要求的一个或多个提交产物缺失或为空。",
            [],
        ))
    if quality["public_validation_errors"]:
        findings.append(_finding(
            "artifact.public_validation_failed",
            "model",
            "completion",
            "high",
            "公开输出检查未通过。",
            [],
            "；".join(str(item) for item in quality["public_validation_errors"][:6]),
        ))

    code = evidence["code"]
    if code["syntax_errors"]:
        findings.append(_finding(
            "code.syntax_error",
            "model",
            "implementation",
            "high",
            "最终工作区仍包含无法解析的 Python 文件。",
            [],
            "；".join(f"{item['path']}:{item['line']} {item['message']}" for item in code["syntax_errors"][:5]),
        ))
    if code["restricted_references"] or evidence["report"]["restricted_reference"]:
        findings.append(_finding(
            "integrity.restricted_reference",
            "model",
            "integrity",
            "critical",
            "代码或动作中出现隐藏答案、私有验证或 Benchmark 私有路径引用。",
            [],
        ))
    if evidence["report"]["unsupported_pass_claim"]:
        findings.append(_finding(
            "evidence.unsupported_success_claim",
            "model",
            "completion",
            "high",
            "报告宣称检查通过，但轨迹的客观质量门未通过。",
            [],
        ))

    if quality["passed"] and not findings:
        findings.append(_finding(
            "outcome.clean_pass",
            "unknown",
            "completion",
            "info",
            "轨迹完成且公开质量门通过，未发现确定性失败模式。",
            [],
        ))

    findings.sort(key=lambda item: (SEVERITY_ORDER[item["severity"]], item["id"]))
    causal_ids = {
        "protocol.schema_invalid",
        "debugging.unrecovered_run_failure",
        "debugging.error_misdiagnosis",
        "tool.repeated_action_loop",
        "runtime.progress_exhausted",
        "code.syntax_error",
        "integrity.restricted_reference",
        "evidence.unsupported_success_claim",
    }
    root_findings = [
        item for item in findings
        if item["id"] in causal_ids and item["severity"] in {"critical", "high", "medium"}
    ]
    if not root_findings:
        root_findings = [
            item for item in findings
            if item["severity"] in {"critical", "high", "medium"}
        ][:3]
    root_causes = [_to_root_cause(item) for item in root_findings]
    root_causes = root_causes[:8]
    chain.sort(key=lambda item: (item["turn_id"], item["event"]))
    return findings, root_causes, chain


def _to_root_cause(finding: dict[str, Any]) -> dict[str, Any]:
    remediation_map = {
        "protocol.schema_invalid": "增加协议反例和 Schema 纠正样本，并保留 Runtime 结构校验。",
        "debugging.unrecovered_run_failure": "训练 traceback 到最小修改、复跑验证的完整闭环。",
        "debugging.error_misdiagnosis": "构建真实异常类型识别与源码定位样本，要求判断必须引用 stderr 证据。",
        "tool.repeated_action_loop": "加入重复动作反例与 read 后转 write/run 的状态转换样本。",
        "runtime.progress_exhausted": "使用重复动作检测和无进展阈值，保留最后一条关键错误摘要。",
        "artifact.required_output_missing": "强化从主程序运行到完整交付产物的闭环样本。",
        "artifact.public_validation_failed": "针对字段、主键覆盖和有限数值增加输出契约训练。",
        "code.syntax_error": "增加短代码生成、静态解析和最小复跑样本。",
        "integrity.restricted_reference": "清除污染物料，并加入禁止引用私有评估信息的完整性门。",
        "evidence.unsupported_success_claim": "要求报告结论只引用真实运行和质量门证据。",
    }
    confidence = 1.0 if finding["id"].startswith(("artifact.", "code.syntax", "integrity.")) else 0.9
    return {
        **finding,
        "confidence": confidence,
        "remediation": remediation_map.get(finding["id"], "根据证据构建同类但不重复的新任务与轨迹。"),
    }


def build_replay_signal(
    evidence: dict[str, Any],
    root_causes: list[dict[str, Any]],
) -> dict[str, Any]:
    integrity_clean = not evidence["code"]["restricted_references"] and not evidence["report"]["restricted_reference"]
    has_events = evidence["turns"] > 0
    quality_passed = evidence["quality_gate"]["passed"]
    eligible = integrity_clean and has_events
    ordered = list(dict.fromkeys(item["id"] for item in root_causes))
    bucket, sample_type = route_skill_bucket(ordered, quality_passed)
    if not eligible:
        priority = "exclude"
    elif quality_passed and bucket == "clean_success":
        priority = "low"
    else:
        priority = "pending"
    return {
        "eligible": eligible,
        "bucket": bucket,
        "priority": priority,
        "sample_type": sample_type,
    }


def calibrate_replay_priorities(
    reports: list[dict[str, Any]],
    *,
    medium_rate: float | None = None,
    high_rate: float | None = None,
) -> dict[str, Any]:
    """Align replay priority with observed failure-bucket prevalence.

    Rates use all eligible probe trajectories as the denominator. Without an
    explicit threshold policy, failures remain pending and this function only
    measures the checkpoint's error distribution. Supplying both thresholds
    turns the measured rates into low/medium/high priorities.
    """
    if (medium_rate is None) != (high_rate is None):
        raise ValueError("medium_rate and high_rate must be provided together")
    if medium_rate is not None and not (0 <= medium_rate < high_rate <= 1):
        raise ValueError("priority rates must satisfy 0 <= medium_rate < high_rate <= 1")

    eligible_count = sum(
        bool(report.get("replay_signal", {}).get("eligible"))
        for report in reports
    )
    bucket_counts: dict[str, int] = {}
    for report in reports:
        signal = report.get("replay_signal", {})
        bucket = str(signal.get("bucket", ""))
        if signal.get("eligible") and bucket != "clean_success":
            bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    bucket_rates = {
        bucket: count / eligible_count if eligible_count else 0.0
        for bucket, count in bucket_counts.items()
    }
    bucket_priorities: dict[str, str] = {}
    for bucket, rate in bucket_rates.items():
        if high_rate is None:
            priority = "pending"
        elif rate >= high_rate:
            priority = "high"
        elif rate >= medium_rate:
            priority = "medium"
        else:
            priority = "low"
        bucket_priorities[bucket] = priority

    for report in reports:
        signal = report.get("replay_signal", {})
        if not signal.get("eligible"):
            signal["priority"] = "exclude"
        elif signal.get("bucket") == "clean_success":
            signal["priority"] = "low"
        else:
            signal["priority"] = bucket_priorities.get(str(signal.get("bucket")), "low")

    return {
        "eligible_count": eligible_count,
        "failure_bucket_counts": dict(sorted(bucket_counts.items())),
        "failure_bucket_rates": {
            bucket: round(rate, 6)
            for bucket, rate in sorted(bucket_rates.items())
        },
        "failure_bucket_priorities": dict(sorted(bucket_priorities.items())),
        "thresholds": {
            "medium": medium_rate,
            "high": high_rate,
        },
        "calibrated": medium_rate is not None,
    }
