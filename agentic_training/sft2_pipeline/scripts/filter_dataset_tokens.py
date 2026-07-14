#!/usr/bin/env python3
"""Remove SFT-2 samples that would be truncated by the training context limit."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from common import DATA_ROOT, read_json, read_jsonl, write_json, write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA_ROOT / "dataset")
    parser.add_argument("--tokenizer", default="/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B")
    parser.add_argument("--max-length", type=int, default=4352)
    parser.add_argument("--min-samples", type=int, default=4000)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    kept_ids, removed, lengths = set(), [], []
    split_counts = {}
    for split in ("train", "valid"):
        path = args.dataset_root / "messages" / f"{split}.jsonl"
        rows = read_jsonl(path)
        kept = []
        for row in rows:
            rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False)
            length = len(tokenizer.encode(rendered, add_special_tokens=False))
            lengths.append(length)
            if length <= args.max_length:
                kept.append(row); kept_ids.add(row["sample_id"])
            else:
                removed.append({"sample_id": row["sample_id"], "split": split, "tokens": length})
        write_jsonl(path, kept)
        split_counts[split] = len(kept)
    samples = [row for row in read_jsonl(args.dataset_root / "samples.jsonl") if row["sample_id"] in kept_ids]
    write_jsonl(args.dataset_root / "samples.jsonl", samples)
    write_jsonl(args.dataset_root / "TOKEN_FILTER_REMOVED.jsonl", removed)
    manifest = read_json(args.dataset_root / "MANIFEST.json")
    manifest.update({
        "sample_count": len(samples),
        "single_step_count": sum(row["window_size"] == 1 for row in samples),
        "two_step_count": sum(row["window_size"] == 2 for row in samples),
        "split_counts": split_counts,
        "family_counts": dict(Counter(row["metadata"]["family"] for row in samples)),
        "action_counts": dict(Counter(row["metadata"]["action_type"] for row in samples)),
        "token_filter": {"max_length": args.max_length, "removed": len(removed), "max_before_filter": max(lengths, default=0)},
    })
    write_json(args.dataset_root / "MANIFEST.json", manifest)
    if len(samples) < args.min_samples:
        raise RuntimeError(f"only {len(samples)} samples remain after token filtering; require {args.min_samples}")
    print(json.dumps(manifest["token_filter"] | {"kept": len(samples), "split_counts": split_counts}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
