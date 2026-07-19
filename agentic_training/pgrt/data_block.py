"""Build a targeted/replay block by supervised Assistant-output tokens."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


TokenCounter = Callable[[str], int]


def assistant_text(record: dict[str, Any]) -> str:
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise ValueError("training record must contain messages")
    parts = [str(item.get("content", "")) for item in messages if item.get("role") == "assistant"]
    if not parts or not any(part.strip() for part in parts):
        raise ValueError("training record has no Assistant output")
    return "\n".join(parts)


def default_character_counter(text: str) -> int:
    """Deterministic dry-run counter; formal blocks must use the model tokenizer."""
    return max(1, len(text))


def tokenizer_counter(model_path: str | Path) -> TokenCounter:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)

    def count(text: str) -> int:
        return max(1, len(tokenizer.encode(text, add_special_tokens=False)))

    return count


def _stable_number(seed: int, record: dict[str, Any]) -> int:
    identity = str(record.get("sample_id") or record.get("task_id") or assistant_text(record)[:200])
    digest = hashlib.sha256(f"{seed}|{identity}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _action_bucket(record: dict[str, Any]) -> str:
    try:
        payload = json.loads(assistant_text(record))
        return str(payload.get("action", {}).get("type", "other"))
    except (json.JSONDecodeError, AttributeError):
        return "other"


def build_token_balanced_block(
    targeted: list[dict[str, Any]],
    history: list[dict[str, Any]],
    *,
    token_counter: TokenCounter,
    replay_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not targeted:
        raise ValueError("targeted training records cannot be empty")
    if not 0 < replay_fraction < 0.5:
        raise ValueError("replay_fraction must be between 0 and 0.5")
    target_ids = {str(item.get("sample_id", "")) for item in targeted}
    candidates = [item for item in history if str(item.get("sample_id", "")) not in target_ids]
    if not candidates:
        raise ValueError("history replay pool is empty after de-duplication")

    target_tokens = sum(token_counter(assistant_text(item)) for item in targeted)
    replay_budget = target_tokens * replay_fraction / (1.0 - replay_fraction)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in candidates:
        buckets[_action_bucket(item)].append(item)
    for values in buckets.values():
        values.sort(key=lambda item: (_stable_number(seed, item), str(item.get("sample_id", ""))))

    token_counts = {
        id(item): token_counter(assistant_text(item))
        for item in candidates
    }
    selected: list[dict[str, Any]] = []
    selected_tokens = 0
    bucket_counts: Counter[str] = Counter()
    while True:
        available = [key for key, values in buckets.items() if values]
        if not available:
            if not selected:
                raise ValueError("history replay pool cannot satisfy the output-token budget")
            break
        choices = [
            (key, index, item)
            for key in available
            for index, item in enumerate(buckets[key])
        ]
        key, index, item = min(
            choices,
            key=lambda choice: (
                abs(selected_tokens + token_counts[id(choice[2])] - replay_budget),
                bucket_counts[choice[0]],
                choice[0],
                _stable_number(seed, choice[2]),
            ),
        )
        next_tokens = selected_tokens + token_counts[id(item)]
        if selected and abs(selected_tokens - replay_budget) <= abs(next_tokens - replay_budget):
            break
        buckets[key].pop(index)
        selected.append(item)
        selected_tokens = next_tokens
        bucket_counts[key] += 1

    combined = [*targeted, *selected]
    random.Random(seed).shuffle(combined)
    total_tokens = target_tokens + selected_tokens
    actual_fraction = selected_tokens / total_tokens
    manifest = {
        "version": "1.0",
        "targeted_samples": len(targeted),
        "history_samples": len(selected),
        "targeted_output_tokens": target_tokens,
        "history_output_tokens": selected_tokens,
        "requested_history_fraction": replay_fraction,
        "actual_history_fraction": round(actual_fraction, 6),
        "history_token_budget": round(replay_budget, 3),
        "history_token_budget_error": round(selected_tokens - replay_budget, 3),
        "history_action_counts": dict(sorted(bucket_counts.items())),
        "seed": seed,
    }
    return combined, manifest


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"JSONL line {line_number} is not an object: {path}")
        records.append(value)
    return records


def write_training_block(
    targeted_path: Path,
    history_path: Path,
    output_path: Path,
    manifest_path: Path,
    *,
    model_path: str | Path | None,
    replay_fraction: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    counter = tokenizer_counter(model_path) if model_path else default_character_counter
    combined, manifest = build_token_balanced_block(
        read_jsonl(targeted_path),
        read_jsonl(history_path),
        token_counter=counter,
        replay_fraction=replay_fraction,
        seed=seed,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in combined),
        encoding="utf-8",
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
