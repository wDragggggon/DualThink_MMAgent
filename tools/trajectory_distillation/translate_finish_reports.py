#!/usr/bin/env python3
"""Translate English-dominant finish reports to Chinese with resumable GPT-5.4 calls."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.teacher_rollout.gpt54_harness_rollout import CodexGPT54Client
from tools.trajectory_distillation.build_protocol_dataset import (
    needs_chinese_report,
    report_translation_key,
)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}-{threading.get_ident()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_path(task_id: str, refined_dir: Path, fresh_dir: Path) -> Path:
    refined = refined_dir / f"{task_id}.json"
    return refined if refined.is_file() else fresh_dir / f"{task_id}.json"


def strip_fence(text: str) -> str:
    value = text.strip()
    match = re.fullmatch(r"```(?:markdown|md)?\s*\n(.*?)\n```", value, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else value


def translation_prompt(report: str) -> str:
    return f"""请把下面这份已经由真实运行结果生成的英文 Markdown 报告翻译成自然、准确的中文。

要求：
- 保留全部事实、数字、公式、文件路径、字段名、指标和限制，不增加原文没有的结论。
- 标题和说明使用中文；代码标识符、公式、文件名可保留英文。
- 不提及模型、训练、评估、基准测试、隐藏答案或翻译过程。
- 只输出翻译后的 Markdown 正文，不要代码块，不要前言。

原文：
{report}
"""


def process_one(
    item: dict[str, Any],
    *,
    output_dir: Path,
    settings: dict[str, Any],
) -> tuple[str, dict[str, str]]:
    key = item["key"]
    cache_path = output_dir / "translations" / f"{key.replace(':', '_')}.json"
    source_hash = hashlib.sha256(item["content"].encode("utf-8")).hexdigest()
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("source_sha256") == source_hash and not needs_chinese_report(cached.get("content", "")):
            return key, cached

    client = CodexGPT54Client(**settings)
    call = client.complete(
        prompt=translation_prompt(item["content"]),
        thread_id=None,
        call_dir=output_dir / "calls" / key.replace(":", "_"),
        call_name="translate",
    )
    if not call.ok:
        raise RuntimeError(f"{key}: {call.error}")
    translated = strip_fence(call.response)
    if needs_chinese_report(translated):
        raise ValueError(f"{key}: translated report is still not Chinese-dominant")
    record = {
        "key": key,
        "content": translated,
        "source_sha256": source_hash,
    }
    atomic_json(cache_path, record)
    return key, record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("agentic_training/problems/manifest.json"))
    parser.add_argument("--refined-dir", type=Path, default=Path("runs/gpt54_protocol_rebuild_v2/refined"))
    parser.add_argument("--fresh-dir", type=Path, default=Path("runs/gpt54_protocol_rebuild_v2/fresh_rollout/trajectories"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/gpt54_protocol_rebuild_v2/finish_report_translation"))
    parser.add_argument("--output", type=Path, default=Path("runs/gpt54_protocol_rebuild_v2/finish_report_zh.json"))
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"), default="low")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--model-timeout", type=int, default=600)
    parser.add_argument("--call-retries", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    args.manifest = args.manifest.resolve()
    args.refined_dir = args.refined_dir.resolve()
    args.fresh_dir = args.fresh_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output = args.output.resolve()

    entries = json.loads(args.manifest.read_text(encoding="utf-8"))["problems"]
    items: list[dict[str, Any]] = []
    for entry in entries:
        task_id = entry["problem_id"]
        trajectory = json.loads(source_path(task_id, args.refined_dir, args.fresh_dir).read_text(encoding="utf-8"))
        for event in trajectory["events"]:
            action = event["output"]["action"]
            if action["type"] == "finish" and needs_chinese_report(action["content"]):
                items.append({
                    "key": report_translation_key(task_id, event["turn_id"]),
                    "content": action["content"],
                })
    if args.limit is not None:
        items = items[:args.limit]

    settings = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "timeout_sec": args.model_timeout,
        "call_retries": args.call_retries,
    }
    translated: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(process_one, item, output_dir=args.output_dir, settings=settings): item
            for item in items
        }
        for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            item = futures[future]
            try:
                key, record = future.result()
                translated[key] = record
                status = "ok"
            except Exception as exc:
                errors.append(str(exc))
                status = f"failed: {exc}"
            print(f"[translate] {index}/{len(items)} {item['key']} {status}", flush=True)

    # Include valid cache files even when this invocation had transient failures.
    for cache_path in sorted((args.output_dir / "translations").glob("*.json")):
        record = json.loads(cache_path.read_text(encoding="utf-8"))
        key = record.get("key")
        if not isinstance(key, str):
            continue
        if not needs_chinese_report(record.get("content", "")):
            translated[key] = record
    atomic_json(args.output, {
        "version": 1,
        "model": args.model,
        "requested": len(items),
        "completed": len(translated),
        "errors": errors,
        "items": dict(sorted(translated.items())),
    })
    if errors or len(translated) != len(items):
        raise SystemExit(f"translation incomplete: completed={len(translated)} requested={len(items)} errors={len(errors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
