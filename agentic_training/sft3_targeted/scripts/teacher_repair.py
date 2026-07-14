#!/usr/bin/env python3
"""Use a configured semantic teacher to repair real SFT3 trajectories."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_ROOT = PROJECT_ROOT / "agentic_training/sft3_targeted"
DATA_ROOT = PIPELINE_ROOT / "data"
SFT2_SCRIPTS = PROJECT_ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))

import teacher_repair as base  # noqa: E402


def load_focus_map() -> Dict[str, Dict[str, str]]:
    manifest = json.loads((DATA_ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    return {
        row["task_id"]: {
            "id": row["training_focus"],
            "name": row["training_focus_name"],
        }
        for row in manifest["tasks"]
    }


FOCUS_MAP: Dict[str, Dict[str, str]] = {}
FAMILY_MAP: Dict[str, str] = {}

FAMILY_GUIDANCE = {
    "sentiment_lexicon": "必须读取公开 lexicon.csv 的 word/score，不得凭常识猜测词分值。",
    "linear_program_vertex": "用公开约束枚举完整可行顶点；自检可行性、objective=c1*x+c2*y 和目标最优性，并允许并列最优点。",
    "shortest_path_network": "将 available 的 0/1、true/false、yes/no 统一解析为布尔值；使用最短路并重建实际路径，再复算距离。",
    "facility_location": "open 必须可解释为 0/1；逐客户核对需求守恒，逐设施核对开放状态和容量。",
    "vehicle_routing": "逐客户恰好覆盖一次；逐车重算载重、时间窗、总时间和几何距离，不能只检查文件存在。",
    "workforce_scheduling": "优先构造可行排班；若使用 scipy.optimize.milp，应通过 LinearConstraint、Bounds 和 integrality 参数建模，并逐班次复核人数、senior、可用性和个人上限。",
    "production_planning": "逐期逐产品验证库存守恒、非负整数产量和周期资源容量。",
    "forecast_inventory": "先保证预测键完整，再验证整数订货、预算、库容和单品上限。",
    "knapsack_selection": "小规模候选应使用枚举、分支限界或动态规划，并在输出前复算预算、人工、数量、平均风险和组别覆盖。",
    "transportation_flow": "使用线性规划或最小费用流满足每个目的地需求等式与来源供给上限，随后按表格重新汇总供需。",
    "assignment_matching": "使用二分匹配、线性和分配或小规模枚举，保证每个任务恰好一次、技能满足且人员容量不超限。",
    "generic_exact": "逐行读取公开 cases.csv，按题面公式或标准精确算法计算；不要凭字段名猜答案，并检查 case_id 完整覆盖。",
}


def teacher_messages(
    problem: Dict[str, Any],
    student: Dict[str, Any],
    prior_attempt: Dict[str, Any] | None,
) -> list[Dict[str, str]]:
    instruction = (PIPELINE_ROOT / "prompts/teacher_review.md").read_text(encoding="utf-8")
    payload: Dict[str, Any] = {
        "problem": problem,
        "training_focus": FOCUS_MAP[problem["problem_id"]],
        "public_validation_guidance": FAMILY_GUIDANCE.get(
            FAMILY_MAP[problem["problem_id"]],
            FAMILY_GUIDANCE["generic_exact"] + " 从公开题面提取可程序化约束，并在报告前独立验证输出结构、覆盖、有限值和核心约束。",
        ),
        "student_trace": base.compact_student_trace(student),
        "required_output_shape": {
            "reviews": [{"turn_id": 0, "verdict": "keep|revise|drop", "reason": "..."}],
            "corrected_outputs": ["完整的 think/action/memory_update 对象，按执行顺序排列"],
            "rule_candidates": [{"rule": "...", "failure_mode": "...", "scope": "至少三个任务族"}],
            "summary": "审校总结",
        },
        "corrected_output_schema": base.ACTION_SCHEMA,
        "privacy_boundary": "只可使用 problem 与 student_trace；没有 verifier、隐藏答案或 Benchmark 数据。",
    }
    if prior_attempt is not None:
        payload["previous_teacher_attempt"] = prior_attempt
        payload["revision_instruction"] = "上一修正版已由本地 harness 重放。请依据公开 replay 事实返回完整的新动作列表，不要只给差异。"
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def add_default(flag: str, value: str | Path) -> None:
    if flag not in sys.argv:
        sys.argv.extend([flag, str(value)])


def main() -> int:
    global FOCUS_MAP, FAMILY_MAP
    FOCUS_MAP = load_focus_map()
    manifest = json.loads((DATA_ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    FAMILY_MAP = {row["task_id"]: row["family"] for row in manifest["tasks"]}
    add_default("--tasks-root", DATA_ROOT / "tasks")
    add_default("--selected-root", DATA_ROOT / "selected_rollouts")
    add_default("--review-root", DATA_ROOT / "teacher_reviews")
    add_default("--corrected-root", DATA_ROOT / "corrected_trajectories")
    add_default("--config", PIPELINE_ROOT / "configs/default.json")
    add_default("--backend", "codex")
    add_default("--model", "gpt-5.6-luna")
    add_default("--reasoning-effort", "medium")
    add_default("--concurrency", "6")
    base.teacher_messages = teacher_messages
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
