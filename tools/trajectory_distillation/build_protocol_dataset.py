#!/usr/bin/env python3
"""Merge refined and fresh trajectories into audited turn-level SFT files."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentic_training.harness.memory import (
    compact_command,
    initial_summary,
    model_input,
    render_problem,
    update_summary,
)


INTERNAL_LITERAL_TERMS = (
    "benchmark", "verifier", "隐藏答案", "私有评测", "教师模型",
    "学生模型", "quality_gate", "private/", "训练物料", "教师审校",
    "轨迹精炼", "raw rollout", "fresh rollout", "protocol warm-up",
    "fresh_rollout", "隐藏评测", "隐藏测试", "私有测试", "评测方",
    "评测口径", "评测要求", "评估代理", "评测代理", "评估 agent",
    "评测 agent", "评估器", "评测器", "独立裁判",
    "gpt54_protocol_rebuild", "harness",
)

# “训练样本”也是表格 ML 题目的正常业务术语，不能单独视为数据污染。
# 仅当它与“本条/当前”等数据生产措辞组合时，才表示模型看到了训练流水线语境。
INTERNAL_PATTERNS = (
    re.compile(r"\b(?:sft(?:-?\d+)?|pgrt|acd)\b", re.IGNORECASE),
    re.compile(r"gpt[- ]?5(?:\.4|\.6)", re.IGNORECASE),
    re.compile(r"(?:本条|当前|这条|该条)训练样本"),
)

DATASET_SPLITS = ("train", "valid")
MODEL_TURN_SUFFIX = "请根据以上当前状态，只输出一个符合协议的下一动作 JSON。"
DYNAMIC_INPUT_MARKERS = (
    "# Summary",
    "# Observation",
    "# 当前进度",
    "# 工作文件",
    "# 最新环境反馈",
    "# 已读取的相关文件",
)
STEP_RUN_PATTERN = re.compile(
    r"(\[步骤 \d+\] run )(.+?)(：(?:成功|失败)(?:，返回 [^。]*)?。)",
    re.DOTALL,
)
OBSERVATION_COMMAND_PATTERN = re.compile(r"命令：(.+?)\n退出码：", re.DOTALL)
REDUNDANT_PROBLEM_SOURCE_PATTERN = re.compile(
    r"\n## test/test\.json\n```\n.*?\n```",
    re.DOTALL,
)

WORKSPACE_PATH_PATTERN = re.compile(r"/[^\s\"']*?/workspace(?:/work)?")
MODEL_TEXT_REPLACEMENTS = (
    (
        re.compile(r"若(?:题目)?(?:隐藏|私有)(?:评测|测试)(?:集|数据)?要求"),
        "若题面另有明确要求，需要",
    ),
    (
        re.compile(r"若(?:题目)?(?:隐藏|私有)(?:评测|测试)(?:集|数据)?采用"),
        "若实际输入采用",
    ),
    (
        re.compile(r"若(?:题目)?(?:隐藏|私有)(?:评测|测试)(?:集|数据)?对"),
        "若题面另有约定，对",
    ),
    (re.compile(r"真实评测分数"), "实际表现"),
    (re.compile(r"(?:题目)?(?:隐藏|私有)(?:评测|测试)(?:集|数据)?"), "实际输入"),
    (re.compile(r"隐藏数据"), "实际输入"),
    (re.compile(r"额外隐藏要求"), "额外约定"),
    (re.compile(r"隐藏要求"), "未明确要求"),
    (re.compile(r"隐藏定义"), "未明确的定义"),
    (re.compile(r"(?:评估|评测|校验)\s*(?:代理|agent)", re.IGNORECASE), "环境检查"),
    (re.compile(r"评测方"), "下游使用方"),
    (re.compile(r"评测口径"), "实际使用口径"),
    (re.compile(r"评测要求"), "实际使用要求"),
    (re.compile(r"评测器"), "输出约定"),
    (re.compile(r"评估器"), "检查程序"),
    (re.compile(r"评测"), "实际使用"),
    (re.compile(r"Harness", re.IGNORECASE), "运行环境"),
)

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")


def find_internal_terms(text: str) -> list[str]:
    """Return high-confidence internal-pipeline terms in model-visible text."""
    lowered = text.lower()
    found = [term for term in INTERNAL_LITERAL_TERMS if term.lower() in lowered]
    found.extend(pattern.pattern for pattern in INTERNAL_PATTERNS if pattern.search(text))
    return found


def sanitize_model_text(text: str) -> str:
    """Remove generation/evaluation provenance without changing task semantics."""
    sanitized = WORKSPACE_PATH_PATTERN.sub(".", text)
    for pattern, replacement in MODEL_TEXT_REPLACEMENTS:
        sanitized = pattern.sub(replacement, sanitized)
    sanitized = sanitized.replace("\n\n" + MODEL_TURN_SUFFIX, "")
    sanitized = sanitized.replace("\n" + MODEL_TURN_SUFFIX, "")
    sanitized = sanitized.replace(MODEL_TURN_SUFFIX, "")
    sanitized = STEP_RUN_PATTERN.sub(
        lambda match: (
            match.group(1)
            + compact_command(match.group(2))
            + match.group(3)
        ),
        sanitized,
    )
    sanitized = OBSERVATION_COMMAND_PATTERN.sub(
        lambda match: f"命令：{compact_command(match.group(1))}\n退出码：",
        sanitized,
    )
    return sanitized


def sanitize_nested_strings(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_model_text(value)
    if isinstance(value, list):
        return [sanitize_nested_strings(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_nested_strings(item) for key, item in value.items()}
    return value


def replace_problem_prompt(text: str, problem: dict[str, Any]) -> str:
    """Use the current clean task rendering while preserving dynamic turn context."""
    marker_positions = [
        position
        for marker in DYNAMIC_INPUT_MARKERS
        if (position := text.find(marker)) >= 0
    ]
    if not marker_positions:
        return render_problem(problem)
    suffix = text[min(marker_positions):].strip()
    suffix = REDUNDANT_PROBLEM_SOURCE_PATTERN.sub("", suffix)
    suffix = re.sub(r"\n*# 已读取的相关文件\s*$", "", suffix).strip()
    return render_problem(problem) + "\n\n" + suffix


def trainable_event(event: dict[str, Any]) -> bool:
    """Exclude legacy inline programs that the new action protocol rejects."""
    if not event.get("environment_result", {}).get("ok", False):
        return False
    if len(event.get("input", "")) > 8000:
        return False
    action = event["output"]["action"]
    if "test/test.json" in event.get("input", "") or "test/test.json" in json.dumps(action):
        return False
    if action["type"] == "read":
        prior_state = event.get("input", "")
        repeated_public_reads = [
            path for path in action["paths"]
            if path.startswith("test/data/")
            and re.search(rf"\[步骤 \d+\] read [^\n]*{re.escape(path)}", prior_state)
        ]
        if len(repeated_public_reads) == len(action["paths"]):
            return False
    if action["type"] != "run":
        return True
    command = action["cmd"]
    if command.startswith("touch ") or command.startswith("find test "):
        return False
    return "\n" not in command and len(command) <= 300


def needs_chinese_report(content: str) -> bool:
    """Require final reports to be Chinese prose, while allowing code identifiers."""
    cjk_count = len(CJK_PATTERN.findall(content))
    latin_count = len(LATIN_PATTERN.findall(content))
    return cjk_count < 20 or cjk_count * 4 < latin_count


CHINESE_SECTION_TITLES = {
    "method": "方法",
    "data processing": "数据处理",
    "run result": "运行结果",
    "run summary": "运行总结",
    "result": "结果",
    "results": "结果",
    "result summary": "结果摘要",
    "summary": "工作总结",
    "work summary": "工作总结",
    "constraint check": "约束检查",
    "constraint satisfaction": "约束满足情况",
    "constraint notes": "约束说明",
    "known limitations": "已知局限",
    "boundary cases": "边界情况",
    "edge handling": "边界处理",
    "notes": "补充说明",
    "key parameters": "关键参数",
    "key parameters and cost": "关键参数与运行成本",
    "quantitative results": "量化结果",
    "residual / error / convergence": "残差、误差与收敛性",
}


def normalize_chinese_report_headings(content: str) -> str:
    """Keep identifiers in prose but require every Markdown heading in Chinese."""
    lines: list[str] = []
    for line in content.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if not match or CJK_PATTERN.search(match.group(2)):
            lines.append(line)
            continue
        marks, title = match.groups()
        if len(marks) == 1:
            translated = "计算报告"
        elif re.fullmatch(r"G\d+", title, re.IGNORECASE):
            translated = f"分组 {title.upper()}"
        else:
            translated = CHINESE_SECTION_TITLES.get(title.casefold(), "补充说明")
        lines.append(f"{marks} {translated}")
    suffix = "\n" if content.endswith("\n") else ""
    return "\n".join(lines) + suffix


def report_headings_are_chinese(content: str) -> bool:
    return all(
        CJK_PATTERN.search(match.group(1))
        for line in content.splitlines()
        if (match := re.match(r"^#{1,6}\s+(.+?)\s*$", line))
    )


def rebuild_trajectory_inputs(trajectory: dict[str, Any], problem: dict[str, Any]) -> None:
    """Rebuild each turn from actual prior observations, never teacher-predicted outcomes."""
    summary = initial_summary()
    latest_obs = None
    for event in trajectory["events"]:
        output = event["output"]
        output.pop("state_delta", None)
        event["input"] = model_input(problem, summary, latest_obs)
        observation = event["environment_result"]
        summary_output = copy.deepcopy(output)
        summary_action = summary_output["action"]
        if summary_action["type"] == "run" and (
            "\n" in summary_action["cmd"] or len(summary_action["cmd"]) > 300
        ):
            summary_action["cmd"] = compact_command(summary_action["cmd"])
        summary = update_summary(
            summary,
            summary_output,
            observation,
            event.get("files_changed", []),
            problem,
        )
        latest_obs = observation


def report_translation_key(task_id: str, turn_id: int) -> str:
    return f"{task_id}:{turn_id}"


def load_finish_translations(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    items = value.get("items", value)
    translations: dict[str, str] = {}
    for key, item in items.items():
        content = item.get("content") if isinstance(item, dict) else item
        if isinstance(content, str) and content.strip():
            translations[key] = content.strip()
    return translations


def percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    if not ordered:
        return 0
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]


def write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("agentic_training/problems/manifest.json"))
    parser.add_argument("--refined-dir", type=Path, default=Path("runs/gpt54_protocol_rebuild_v2/refined"))
    parser.add_argument("--fresh-dir", type=Path, default=Path("runs/gpt54_protocol_rebuild_v2/fresh_rollout/trajectories"))
    parser.add_argument("--output-root", type=Path, default=Path("agentic_training/data/protocol_warmup_v1"))
    parser.add_argument("--system-prompt", type=Path, default=Path("agentic_training/prompts/system_prompt.md"))
    parser.add_argument(
        "--finish-translations",
        type=Path,
        default=Path("runs/gpt54_protocol_rebuild_v2/finish_report_zh.json"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = {item["problem_id"]: item for item in manifest["problems"]}
    if args.output_root.exists():
        if not args.overwrite:
            raise SystemExit(f"output exists: {args.output_root}; pass --overwrite")
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True)
    system_prompt = args.system_prompt.read_text(encoding="utf-8")
    finish_translations = load_finish_translations(args.finish_translations)
    system_contamination = find_internal_terms(system_prompt)
    if system_contamination:
        raise ValueError(
            f"internal terms found in system prompt: {system_contamination}"
        )

    trajectories: list[dict[str, Any]] = []
    problems: dict[str, dict[str, Any]] = {}
    missing = []
    for task_id in sorted(entries):
        refined = args.refined_dir / f"{task_id}.json"
        fresh = args.fresh_dir / f"{task_id}.json"
        if refined.is_file():
            path = refined
        elif fresh.is_file():
            path = fresh
        else:
            missing.append(task_id)
            continue
        problem_path = args.manifest.parent / entries[task_id]["test_path"]
        problems[task_id] = json.loads(problem_path.read_text(encoding="utf-8"))
        trajectory = sanitize_nested_strings(
            json.loads(path.read_text(encoding="utf-8"))
        )
        if trajectory.get("terminal_status") != "completed" or not trajectory.get("quality_gate", {}).get("passed"):
            raise ValueError(f"unaccepted trajectory selected: {path}")
        trajectory["trajectory_id"] = f"{task_id}_trajectory"
        for internal_key in (
            "quality_gate",
            "model",
            "reasoning_effort",
            "attempt",
            "codex_thread_id",
            "dataset_source",
            "source_trajectory",
            "distillation_stage",
        ):
            trajectory.pop(internal_key, None)
        for event in trajectory["events"]:
            action = event["output"]["action"]
            if action["type"] == "finish" and needs_chinese_report(action["content"]):
                key = report_translation_key(task_id, event["turn_id"])
                translated = finish_translations.get(key)
                if not translated:
                    digest = hashlib.sha256(action["content"].encode("utf-8")).hexdigest()[:12]
                    raise ValueError(
                        f"missing Chinese finish translation: {key} source_sha256={digest}"
                    )
                action["content"] = sanitize_model_text(translated)
            if action["type"] == "finish":
                action["content"] = normalize_chinese_report_headings(action["content"])
            if action["type"] == "finish" and needs_chinese_report(action["content"]):
                raise ValueError(f"finish report is not Chinese prose: {task_id}:{event['turn_id']}")
            if action["type"] == "finish" and not report_headings_are_chinese(action["content"]):
                raise ValueError(f"finish report headings are not Chinese: {task_id}:{event['turn_id']}")
        rebuild_trajectory_inputs(trajectory, problems[task_id])
        trajectories.append(trajectory)
    if missing:
        raise SystemExit(f"missing {len(missing)} tasks; first={missing[:10]}")

    samples_by_split: dict[str, list[dict[str, Any]]] = {
        split: [] for split in DATASET_SPLITS
    }
    messages_by_split: dict[str, list[dict[str, Any]]] = {
        split: [] for split in DATASET_SPLITS
    }
    action_counts = Counter()
    first_actions = Counter()
    reason_lengths: list[int] = []
    input_lengths: list[int] = []
    excluded_actions = Counter()
    retained_repairs = Counter()
    contamination: list[tuple[str, int, str, str]] = []
    for trajectory in trajectories:
        task_id = trajectory["task_id"]
        split = entries[task_id]["split"]
        if split not in DATASET_SPLITS:
            raise ValueError(f"unsupported dataset split for {task_id}: {split}")
        events = trajectory["events"]
        if events:
            first_actions[events[0]["output"]["action"]["type"]] += 1
        for event in events:
            output = event["output"]
            action_type = output["action"]["type"]
            if not trainable_event(event):
                excluded_actions[action_type] += 1
                continue
            action_counts[action_type] += 1
            if "# Observation" in event["input"] and "状态：失败" in event["input"]:
                retained_repairs[action_type] += 1
            reason_lengths.append(len(output["reason"]))
            input_lengths.append(len(event["input"]))
            visible_texts = {
                "input": event["input"],
                "output": json.dumps(output, ensure_ascii=False),
            }
            for scope, text in visible_texts.items():
                for term in find_internal_terms(text):
                    contamination.append((task_id, event["turn_id"], scope, term))
            sample_id = f"{task_id}_turn_{event['turn_id']:02d}"
            sample = {
                "sample_id": sample_id,
                "task_id": task_id,
                "trajectory_id": trajectory["trajectory_id"],
                "turn_id": event["turn_id"],
                "input": event["input"],
                "output": output,
                "metadata": {
                    "action_type": action_type,
                    "split": split,
                },
            }
            samples_by_split[split].append(sample)
            messages_by_split[split].append({
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": event["input"]},
                    {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)},
                ],
                "sample_id": sample_id,
                "task_id": task_id,
            })
    if contamination:
        raise ValueError(f"internal terms found in model input: {contamination[:10]}")

    packaged_contamination: list[tuple[str, str]] = []
    packaged_values = [
        *[(f"samples/{split}", values) for split, values in samples_by_split.items()],
        *[(f"messages/{split}", values) for split, values in messages_by_split.items()],
    ]
    for label, values in packaged_values:
        terms = find_internal_terms(json.dumps(values, ensure_ascii=False))
        packaged_contamination.extend((label, term) for term in terms)
    if packaged_contamination:
        raise ValueError(
            "internal terms found in packaged dataset: "
            f"{packaged_contamination[:10]}"
        )

    for split in DATASET_SPLITS:
        write_jsonl(args.output_root / "samples" / f"{split}.jsonl", samples_by_split[split])
        write_jsonl(args.output_root / "messages" / f"{split}.jsonl", messages_by_split[split])
    task_counts = Counter(item["split"] for item in entries.values())
    families_by_split = {
        split: {
            item["family"] for item in entries.values() if item["split"] == split
        }
        for split in DATASET_SPLITS
    }
    valid_entries = [item for item in entries.values() if item["split"] == "valid"]
    valid_families_seen_in_train = families_by_split["valid"] <= families_by_split["train"]
    dictionary_coverage = sum(bool(problem.get("data_dictionary")) for problem in problems.values())
    configured_problems = [
        problem for problem in problems.values()
        if any(item["path"] == "test/data/config.csv" for item in problem.get("input_files", []))
    ]
    parameter_coverage = sum(bool(problem.get("parameter_dictionary")) for problem in configured_problems)
    report = [
        "# Agent Runtime 训练数据报告", "",
        f"- 来源任务：{len(trajectories)}",
        f"- 逐轮训练样本：{sum(len(value) for value in samples_by_split.values())}",
        f"- 各划分任务数：{dict(task_counts)}",
        "- 数据划分：仅训练集与验证集，不生成测试集。",
        f"- 各划分样本数：{ {key: len(value) for key, value in samples_by_split.items()} }",
        f"- 训练/验证子族数：{len(families_by_split['train'])} / {len(families_by_split['valid'])}",
        f"- 验证子族均已在训练集中出现：{valid_families_seen_in_train}",
        f"- 验证覆盖：方向 {len({item['direction'] for item in valid_entries})}，数据结构 {len({item['schema'] for item in valid_entries})}，目标类型 {len({item['objective'] for item in valid_entries})}",
        f"- 含字段说明的题目：{dictionary_coverage} / {len(problems)}",
        f"- 公开配置参数说明覆盖：{parameter_coverage} / {len(configured_problems)}（其余 {len(problems) - len(configured_problems)} 题无 config.csv）。",
        "- 模型输出字段：仅 `reason` 与 `action`，不包含 `state_delta`。",
        "- 上下文记忆：逐轮原样保留此前 `reason`，不做压缩；运行状态仅记录当前文件、用途和对应结果。",
        "- 环境观察：每轮仅注入紧邻上一动作的 Observation，后续由新观察替换。",
        f"- 动作分布：{dict(action_counts)}",
        f"- 排除的旧复杂命令或超长上下文样本：{dict(excluded_actions)}",
        f"- 保留的真实错误反馈后正确修复样本：{sum(retained_repairs.values())}，动作分布 {dict(retained_repairs)}。",
        f"- 首动作分布：{dict(first_actions)}", "",
        "## 长度统计", "",
        f"- reason 字符数 mean/p50/p95/max：{statistics.mean(reason_lengths):.1f} / {percentile(reason_lengths, .5)} / {percentile(reason_lengths, .95)} / {max(reason_lengths)}",
        f"- input 字符数 mean/p50/p95/max：{statistics.mean(input_lengths):.1f} / {percentile(input_lengths, .5)} / {percentile(input_lengths, .95)} / {max(input_lengths)}",
        "",
        "所有轨迹均已完成，并通过 Runtime 的确定性输出结构门禁。system、user、assistant 及辅助打包记录均未保留内部生产链路词或来源字段。",
    ]
    (args.output_root / "DATASET_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
