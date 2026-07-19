"""Build PGRT replay plans on a fresh problem bank from TRACE distributions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_training.evaluation.skills import SKILL_BUCKETS

try:
    from .trajectory_scenarios import CONSTRAINT_DIRECTIONS, PROBE_FAMILIES
except ImportError:  # Support direct script execution from the repository root.
    from trajectory_scenarios import CONSTRAINT_DIRECTIONS, PROBE_FAMILIES


VALID_PRIORITIES = {"low", "medium", "high"}
SEMANTIC_FAMILIES = set(PROBE_FAMILIES)


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _stable_number(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _allocate_counts(rates: dict[str, float], count: int) -> dict[str, int]:
    if count <= 0:
        raise ValueError("replay count must be positive")
    active = {bucket: rate for bucket, rate in rates.items() if rate > 0}
    if not active:
        raise ValueError("TRACE distribution contains no positive failure bucket rate")
    total = sum(active.values())
    raw = {bucket: count * rate / total for bucket, rate in active.items()}
    allocated = {bucket: int(value) for bucket, value in raw.items()}
    remaining = count - sum(allocated.values())
    order = sorted(
        active,
        key=lambda bucket: (-(raw[bucket] - allocated[bucket]), bucket),
    )
    for bucket in order[:remaining]:
        allocated[bucket] += 1
    return allocated


def _compatible(entry: dict[str, Any], bucket: str) -> bool:
    if bucket == "understanding":
        return entry.get("schema") != "wide_table" or entry.get("family") in SEMANTIC_FAMILIES
    if bucket == "strategy":
        return (
            entry.get("family") in SEMANTIC_FAMILIES
            or entry.get("direction") in CONSTRAINT_DIRECTIONS
        )
    return True


def build_replay_plan(
    problem_manifest: dict[str, Any],
    skill_distribution: dict[str, Any],
    *,
    count: int,
    seed: int,
    problem_manifest_sha256: str,
) -> dict[str, Any]:
    """Assign calibrated PGRT skills to different, freshly generated tasks."""
    if skill_distribution.get("mode") != "pgrt":
        raise ValueError("skill distribution must come from TRACE PGRT mode")
    entries = problem_manifest.get("problems")
    if not isinstance(entries, list) or not entries:
        raise ValueError("problem manifest must contain a non-empty problems array")
    if count > len(entries):
        raise ValueError("replay count cannot exceed the fresh problem count")

    probe_context = skill_distribution.get("probe_context", {})
    probe_digest = str(probe_context.get("source_manifest_sha256") or "")
    if probe_digest and probe_digest == problem_manifest_sha256:
        raise ValueError("replay tasks must come from a different problem-bank instance")

    priorities = skill_distribution.get("priorities", {})
    rates = skill_distribution.get("skill_frequencies", {})
    errors = skill_distribution.get("errors", {})
    if not isinstance(priorities, dict) or not isinstance(rates, dict):
        raise ValueError("skill distribution priorities and skill_frequencies must be objects")
    if not isinstance(errors, dict):
        raise ValueError("skill distribution errors must be an object")
    active_rates: dict[str, float] = {}
    for bucket, rate_value in rates.items():
        priority = priorities.get(bucket)
        if bucket not in SKILL_BUCKETS:
            continue
        if priority not in VALID_PRIORITIES:
            raise ValueError(f"bucket {bucket} has unresolved priority: {priority}")
        rate = float(rate_value)
        if not 0 <= rate <= 1:
            raise ValueError(f"bucket {bucket} has invalid failure rate: {rate}")
        if rate > 0:
            examples = errors.get(bucket)
            if not isinstance(examples, list) or not any(str(item).strip() for item in examples):
                raise ValueError(f"skill {bucket} has no observed error description")
            active_rates[bucket] = rate
    allocation = _allocate_counts(active_rates, count)

    selected_ids: set[str] = set()
    plans: list[dict[str, Any]] = []
    diversity_counts = {
        "direction": Counter(),
        "family": Counter(),
        "schema": Counter(),
    }
    for bucket in sorted(allocation, key=lambda item: (-active_rates[item], item)):
        candidates = [
            entry for entry in entries
            if str(entry["problem_id"]) not in selected_ids and _compatible(entry, bucket)
        ]
        required = allocation[bucket]
        if len(candidates) < required:
            candidates.extend(
                entry for entry in entries
                if str(entry["problem_id"]) not in selected_ids
                and entry not in candidates
            )
        if len(candidates) < required:
            raise ValueError(f"not enough fresh tasks for bucket {bucket}")
        chosen: list[dict[str, Any]] = []
        for _ in range(required):
            candidates.sort(key=lambda entry: (
                diversity_counts["direction"][str(entry.get("direction"))],
                diversity_counts["family"][str(entry.get("family"))],
                diversity_counts["schema"][str(entry.get("schema"))],
                _stable_number(seed, bucket, entry["problem_id"]),
                str(entry["problem_id"]),
            ))
            entry = candidates.pop(0)
            chosen.append(entry)
            for key in diversity_counts:
                diversity_counts[key][str(entry.get(key))] += 1
        error_examples = [
            str(item).strip() for item in errors[bucket] if str(item).strip()
        ]
        for index, entry in enumerate(chosen):
            task_id = str(entry["problem_id"])
            selected_ids.add(task_id)
            plans.append({
                "plan_id": f"{task_id}_{bucket}",
                "task_id": task_id,
                "direction": entry.get("direction"),
                "family": entry.get("family"),
                "schema": entry.get("schema"),
                "signal": {
                    "skill": bucket,
                    "error": error_examples[index % len(error_examples)],
                    "priority": priorities[bucket],
                },
                "trajectory_policy": {
                    "max_supervised_steps": 2,
                    "allow_synthetic_failure": False,
                    "requires_observed_failure": bucket == "debugging",
                    "require_harness_replay": True,
                },
            })

    if len(plans) != count or len(selected_ids) != count:
        raise RuntimeError("replay plan is not complete and unique")
    plans.sort(key=lambda item: item["task_id"])
    return {
        "version": "1.0",
        "role": "pgrt_replay_generation",
        "seed": seed,
        "task_count": count,
        "source_problem_manifest_sha256": problem_manifest_sha256,
        "source_probe_manifest_sha256": probe_digest or None,
        "source_probe_context": probe_context,
        "allocation": dict(sorted(allocation.items())),
        "priority_counts": dict(sorted(Counter(
            item["signal"]["priority"] for item in plans
        ).items())),
        "rules": [
            "回放任务必须与触发统计的 Probe 题库实例不同。",
            "每个样本最多监督一个动作或两个连续动作。",
            "debugging 样本必须来自新实例上的真实运行错误，不得伪造 traceback。",
            "候选只有通过 Harness 干净重放和数据审计后才能进入训练。",
            "私有 skill、error、priority 和评估术语不得进入模型可见输入输出。",
        ],
        "plans": plans,
    }


def write_replay_plan(
    problem_root: Path,
    skill_distribution_path: Path,
    *,
    output: Path | None = None,
    count: int,
    seed: int | None = None,
) -> dict[str, Any]:
    problem_root = problem_root.resolve()
    manifest_path = problem_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_raw = manifest_path.read_bytes()
    problem_manifest = json.loads(manifest_raw)
    distribution = _read_object(skill_distribution_path.resolve())
    actual_seed = int(problem_manifest.get("seed", 0) if seed is None else seed)
    plan = build_replay_plan(
        problem_manifest,
        distribution,
        count=count,
        seed=actual_seed,
        problem_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
    )
    destination = output or problem_root / "pgrt_replay_plan.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan
