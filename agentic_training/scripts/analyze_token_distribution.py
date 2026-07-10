#!/usr/bin/env python3
"""Measure token-length distributions for chat-style SFT JSONL files."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, Iterable


DEFAULT_TOKENIZER = "/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B"
DEFAULT_DATA_DIR = "agentic_training/data/sft1/messages"
DEFAULT_OUTPUT_DIR = "agentic_training/data/sft1/token_stats"
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
HISTOGRAM_BOUNDS = (1024, 2048, 4096, 8192, 16384, 32768)


def percentile(sorted_values: list[int], percent: int) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def describe(values: Iterable[int]) -> dict[str, int | float]:
    data = sorted(values)
    if not data:
        return {"count": 0}
    result: dict[str, int | float] = {
        "count": len(data),
        "sum": sum(data),
        "mean": round(fmean(data), 2),
        "std": round(pstdev(data), 2),
        "min": data[0],
    }
    for value in PERCENTILES:
        result[f"p{value}"] = round(percentile(data, value), 2)
    result["max"] = data[-1]
    return result


def histogram(values: Iterable[int]) -> list[dict[str, int | float | str]]:
    data = list(values)
    counts = [0] * (len(HISTOGRAM_BOUNDS) + 1)
    for value in data:
        index = 0
        while index < len(HISTOGRAM_BOUNDS) and value > HISTOGRAM_BOUNDS[index]:
            index += 1
        counts[index] += 1

    labels = []
    previous = 0
    for bound in HISTOGRAM_BOUNDS:
        labels.append(f"{previous + 1}-{bound}")
        previous = bound
    labels.append(f">{HISTOGRAM_BOUNDS[-1]}")
    total = len(data)
    return [
        {
            "range": label,
            "count": count,
            "percentage": round(count * 100 / total, 2) if total else 0.0,
        }
        for label, count in zip(labels, counts)
    ]


def extract_action_type(assistant_content: str) -> str:
    try:
        payload = json.loads(assistant_content)
        action = payload.get("action", {})
        if isinstance(action, dict) and isinstance(action.get("type"), str):
            return action["type"]
    except (json.JSONDecodeError, TypeError):
        pass
    return "unknown"


def render_and_encode(tokenizer: Any, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    return tokenizer.encode(rendered, add_special_tokens=False)


def common_prefix_length(left: list[int], right: list[int]) -> int:
    index = 0
    while index < min(len(left), len(right)) and left[index] == right[index]:
        index += 1
    return index


def read_rows(path: Path, max_rows: int | None) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if max_rows is not None and line_number > max_rows:
                break
            if line.strip():
                yield line_number, json.loads(line)


def collect_stats(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "缺少 transformers。请使用 swift-vllm 环境运行，或安装 transformers。"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )

    records: list[dict[str, Any]] = []
    prefix_mismatch_count = 0
    malformed_count = 0
    files_read: list[str] = []

    for split in args.splits:
        path = args.data_dir / f"{split}.jsonl"
        if not path.exists():
            raise SystemExit(f"找不到数据文件：{path}")
        files_read.append(str(path))

        for line_number, row in read_rows(path, args.max_rows):
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                malformed_count += 1
                continue
            if messages[-1].get("role") != "assistant":
                malformed_count += 1
                continue

            full_ids = render_and_encode(
                tokenizer, messages, add_generation_prompt=False
            )
            prompt_ids = render_and_encode(
                tokenizer, messages[:-1], add_generation_prompt=True
            )
            shared_prefix_tokens = common_prefix_length(full_ids, prompt_ids)
            prefix_matches = shared_prefix_tokens == len(prompt_ids)
            if not prefix_matches:
                prefix_mismatch_count += 1

            role_tokens = defaultdict(int)
            for message in messages:
                content = message.get("content", "")
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                role_tokens[message.get("role", "unknown")] += len(
                    tokenizer.encode(content, add_special_tokens=False)
                )

            assistant_content = messages[-1].get("content", "")
            # Qwen3.5 adds a <think> scaffold to the generation prompt. The
            # completed assistant message closes that scaffold, so its exact
            # token prefix can differ at the final newline token boundary.
            target_tokens = len(full_ids) - shared_prefix_tokens
            records.append(
                {
                    "split": split,
                    "line_number": line_number,
                    "action": extract_action_type(assistant_content),
                    "sequence_tokens": len(full_ids),
                    "prompt_tokens": len(prompt_ids),
                    "assistant_target_tokens": target_tokens,
                    "system_raw_tokens": role_tokens["system"],
                    "user_raw_tokens": role_tokens["user"],
                    "assistant_raw_tokens": role_tokens["assistant"],
                    "prefix_matches": prefix_matches,
                }
            )

    def group_summary(group: list[dict[str, Any]]) -> dict[str, Any]:
        sequence_values = [item["sequence_tokens"] for item in group]
        prompt_values = [item["prompt_tokens"] for item in group]
        assistant_values = [item["assistant_target_tokens"] for item in group]
        assistant_content_values = [item["assistant_raw_tokens"] for item in group]
        return {
            "samples": len(group),
            "sequence_tokens": describe(sequence_values),
            "prompt_tokens": describe(prompt_values),
            "assistant_target_tokens": describe(assistant_values),
            "assistant_content_tokens": describe(assistant_content_values),
            "sequence_histogram": histogram(sequence_values),
            "over_context_limit": sum(
                value > args.context_limit for value in sequence_values
            ),
            "over_output_limit": sum(
                value > args.output_limit for value in assistant_values
            ),
        }

    split_groups = {
        split: [record for record in records if record["split"] == split]
        for split in args.splits
    }
    action_groups = defaultdict(list)
    for record in records:
        action_groups[record["action"]].append(record)

    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tokenizer": {
            "path": str(args.tokenizer),
            "class": type(tokenizer).__name__,
            "transformers_version": transformers.__version__,
            "model_max_length": tokenizer.model_max_length,
            "method": "apply_chat_template(tokenize=False), then tokenizer.encode",
            "assistant_target_method": "full sequence suffix after longest token prefix shared with generation prompt",
        },
        "inputs": {
            "files": files_read,
            "splits": args.splits,
            "context_limit": args.context_limit,
            "output_limit": args.output_limit,
            "max_rows_per_split": args.max_rows,
        },
        "validation": {
            "malformed_samples_skipped": malformed_count,
            "prompt_full_prefix_mismatches": prefix_mismatch_count,
        },
        "overall": group_summary(records),
        "by_split": {name: group_summary(group) for name, group in split_groups.items()},
        "by_action": {
            name: group_summary(group) for name, group in sorted(action_groups.items())
        },
        "action_counts": dict(sorted(Counter(r["action"] for r in records).items())),
    }
    return report, records


def metric_row(name: str, stats: dict[str, Any]) -> str:
    return (
        f"| {name} | {stats['min']} | {stats['p25']:.2f} | {stats['p50']:.2f} | "
        f"{stats['p75']:.2f} | {stats['p90']:.2f} | {stats['p95']:.2f} | "
        f"{stats['p99']:.2f} | {stats['max']} | {stats['mean']:.2f} |"
    )


def build_markdown(report: dict[str, Any]) -> str:
    overall = report["overall"]
    inputs = report["inputs"]
    tokenizer = report["tokenizer"]
    total = overall["samples"]
    context_over = overall["over_context_limit"]
    output_over = overall["over_output_limit"]

    lines = [
        "# SFT1 Token 分布报告",
        "",
        f"- 样本数：**{total:,}**",
        f"- Tokenizer：`{tokenizer['path']}`（`{tokenizer['class']}`）",
        f"- Transformers：`{tokenizer['transformers_version']}`",
        f"- 统计方法：先应用模型 chat template，再由 tokenizer 编码",
        f"- 上下文上限：`{inputs['context_limit']:,}` token",
        f"- 单轮输出上限：`{inputs['output_limit']:,}` token",
        "",
        "## 总体分布",
        "",
        "| 指标 | min | p25 | p50 | p75 | p90 | p95 | p99 | max | mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        metric_row("完整序列", overall["sequence_tokens"]),
        metric_row("Prompt", overall["prompt_tokens"]),
        metric_row("Assistant 生成目标", overall["assistant_target_tokens"]),
        metric_row("Assistant JSON 原文", overall["assistant_content_tokens"]),
        "",
        f"完整序列超过上下文上限：**{context_over}**（{context_over * 100 / total:.2f}%）",
        "",
        f"Assistant 超过输出上限：**{output_over}**（{output_over * 100 / total:.2f}%）",
        "",
        "## 数据集划分",
        "",
        "| Split | 样本数 | 序列均值 | 序列 p95 | 序列最大值 | Assistant 均值 | Assistant p95 | Assistant 最大值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in report["by_split"].items():
        seq = stats["sequence_tokens"]
        assistant = stats["assistant_target_tokens"]
        lines.append(
            f"| {name} | {stats['samples']:,} | {seq['mean']:.2f} | {seq['p95']:.2f} | "
            f"{seq['max']} | {assistant['mean']:.2f} | {assistant['p95']:.2f} | {assistant['max']} |"
        )

    lines.extend(
        [
            "",
            "## 动作类型",
            "",
            "| Action | 样本数 | 占比 | 序列均值 | Assistant 均值 | Assistant p95 | Assistant 最大值 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, stats in report["by_action"].items():
        seq = stats["sequence_tokens"]
        assistant = stats["assistant_target_tokens"]
        lines.append(
            f"| {name} | {stats['samples']:,} | {stats['samples'] * 100 / total:.2f}% | "
            f"{seq['mean']:.2f} | {assistant['mean']:.2f} | {assistant['p95']:.2f} | {assistant['max']} |"
        )

    lines.extend(
        [
            "",
            "## 完整序列长度区间",
            "",
            "| Token 区间 | 样本数 | 占比 |",
            "|---|---:|---:|",
        ]
    )
    for bucket in overall["sequence_histogram"]:
        lines.append(
            f"| {bucket['range']} | {bucket['count']:,} | {bucket['percentage']:.2f}% |"
        )

    validation = report["validation"]
    train = report["by_split"].get("train")
    lines.extend(
        [
            "",
            "## 训练预算参考",
            "",
            f"- 全量完整序列 token：`{overall['sequence_tokens']['sum']:,}`。",
            f"- 全量 Assistant 生成目标 token：`{overall['assistant_target_tokens']['sum']:,}`。",
            f"- 全量 Assistant JSON 原文 token：`{overall['assistant_content_tokens']['sum']:,}`。",
        ]
    )
    if train:
        lines.extend(
            [
                f"- Train 每个 epoch 完整序列 token：`{train['sequence_tokens']['sum']:,}`。",
                f"- Train 每个 epoch Assistant 生成目标 token：`{train['assistant_target_tokens']['sum']:,}`。",
                f"- Train 每个 epoch Assistant JSON 原文 token：`{train['assistant_content_tokens']['sum']:,}`。",
            ]
        )
    lines.extend(
        [
            "",
            "## 一致性检查",
            "",
            f"- 跳过的非法样本：`{validation['malformed_samples_skipped']}`。",
            f"- Qwen `<think>` 脚手架导致 token 边界调整的样本：`{validation['prompt_full_prefix_mismatches']}`。",
            "",
            "> `assistant_target_tokens` 是从 generation prompt 继续生成完整答案所需的 token；`assistant_content_tokens` 只统计数据中的 Assistant JSON。训练时的精确 loss token 数仍由训练框架的 assistant mask 决定。",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    report: dict[str, Any], records: list[dict[str, Any]], output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "token_stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "TOKEN_DISTRIBUTION.md").write_text(
        build_markdown(report), encoding="utf-8"
    )
    fields = [
        "split",
        "line_number",
        "action",
        "sequence_tokens",
        "prompt_tokens",
        "assistant_target_tokens",
        "system_raw_tokens",
        "user_raw_tokens",
        "assistant_raw_tokens",
        "prefix_matches",
    ]
    with (output_dir / "sample_token_lengths.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="统计 chat messages JSONL 的真实 tokenizer 长度分布。"
    )
    parser.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR))
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--context-limit", type=int, default=32768)
    parser.add_argument("--output-limit", type=int, default=8192)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="允许 AutoTokenizer 访问网络；默认只读取本地 tokenizer。",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.local_files_only = not args.allow_download
    report, records = collect_stats(args)
    write_outputs(report, records, args.output_dir)
    overall = report["overall"]
    print(f"已统计 {overall['samples']:,} 条样本。")
    print(f"完整序列：mean={overall['sequence_tokens']['mean']}, p95={overall['sequence_tokens']['p95']}, max={overall['sequence_tokens']['max']}")
    print(f"Assistant：mean={overall['assistant_target_tokens']['mean']}, p95={overall['assistant_target_tokens']['p95']}, max={overall['assistant_target_tokens']['max']}")
    print(f"结果目录：{args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
