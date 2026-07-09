#!/usr/bin/env python3
"""Finite-budget prompt-loop-engineering curriculum runner.

Default protocol:
  - sample 10 training tasks and 10 held-out tasks per big round
  - run current rule bank on training tasks
  - add at most 3 general rules from teacher analysis
  - rerun the same training tasks with candidate rules
  - run current and candidate rules on held-out tasks
  - accept candidate only if training does not regress and held-out improves
  - stop after at most 6 big rounds or early-stop criteria
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPT_DIR = Path(__file__).resolve().parent
import prompt_loop_analysis as teacher  # noqa: E402


DEFAULT_ENV = {
    "CUDA_VISIBLE_DEVICES": "0",
    "PATH": "/home/wenlong/miniforge3-clean/envs/swift-vllm/bin:/usr/local/bin:/usr/bin:/bin",
    "LD_LIBRARY_PATH": "/home/wenlong/miniforge3-clean/envs/swift-vllm/lib",
    "MPLCONFIGDIR": "/tmp/matplotlib-swift-vllm",
}


def resolve_workspace_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT / path


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def copy_json(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def problem_dir_from_record(dataset_root: Path, record: Dict[str, Any]) -> Path:
    problem_path = Path(record["problem_path"])
    # problem_path is "problems/LAO_xxx/problem.json".
    return dataset_root / problem_path.parent


def select_tasks(
    manifest_path: Path,
    dataset_root: Path,
    categories: Sequence[str],
    train_size: int,
    heldout_size: int,
    seed: int,
) -> Dict[str, Any]:
    manifest = read_json(manifest_path)
    records = [
        p for p in manifest["problems"]
        if not categories or p["category_id"] in categories
    ]
    if len(records) < train_size + heldout_size:
        raise ValueError(
            f"not enough tasks for split: need {train_size + heldout_size}, got {len(records)} "
            f"for categories={categories}"
        )
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    train = shuffled[:train_size]
    heldout = shuffled[train_size:train_size + heldout_size]
    return {
        "seed": seed,
        "categories": list(categories),
        "train": normalize_records(dataset_root, train),
        "heldout": normalize_records(dataset_root, heldout),
    }


def normalize_records(dataset_root: Path, records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for record in records:
        out.append({
            "problem_id": record["problem_id"],
            "title": record.get("title", ""),
            "category_id": record["category_id"],
            "category_name": record.get("category_name", ""),
            "problem_dir": str(problem_dir_from_record(dataset_root, record)),
        })
    return out


def subprocess_env(args: argparse.Namespace) -> Dict[str, str]:
    env = os.environ.copy()
    if args.set_vllm_env:
        env.update(DEFAULT_ENV)
    if args.cuda_visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    return env


def run_student_task(
    args: argparse.Namespace,
    task: Dict[str, Any],
    rule_bank: Path,
    work_dir: Path,
    log_path: Path,
) -> Dict[str, Any]:
    cmd = [
        args.student_python,
        str(ROOT / "prompt_loop_engineering" / "scripts" / "run_student_iteration.py"),
        "--problem-dir", task["problem_dir"],
        "--work-dir", str(work_dir),
        "--rule-bank", str(rule_bank),
        "--base-prompt", str(resolve_workspace_path(args.base_prompt)),
        "--max-steps", str(args.max_steps),
        "--max-new-tokens", str(args.max_new_tokens),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--code-timeout", str(args.code_timeout),
        "--solution-python", args.solution_python,
        "--backend", args.backend,
        "--overwrite",
    ]
    if args.dry_run:
        write_text(log_path, "DRY RUN:\n" + " ".join(cmd))
        return {"returncode": 0, "dry_run": True}
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=subprocess_env(args),
        timeout=args.task_timeout,
    )
    write_text(log_path, "STDOUT:\n" + proc.stdout + "\n\nSTDERR:\n" + proc.stderr)
    return {"returncode": proc.returncode}


def analyze_task(rule_bank: Path, work_dir: Path, analysis_dir: Path, max_new_rules: int) -> Dict[str, Any]:
    trace_path = work_dir / "trace.json"
    eval_path = work_dir / "evaluation.json"
    if not trace_path.exists() or not eval_path.exists():
        result = {
            "score": {"total": 0.0, "parts": {}, "notes": ["missing trace/evaluation"]},
            "analysis": {
                "matched_failure_patterns": [{"id": "missing_trace", "category": "execution", "summary": "缺少 trace 或 evaluation。"}],
                "proposed_rules": [],
                "teacher_notes": ["该任务没有生成完整运行记录。"],
            },
            "evaluation": {"valid": False, "errors": ["missing trace/evaluation"]},
        }
        write_json(analysis_dir / "score.json", result["score"])
        write_json(analysis_dir / "analysis.json", result["analysis"])
        write_json(analysis_dir / "evaluation.json", result["evaluation"])
        return result

    trace, evaluation = teacher.load_trace_and_eval(trace_path, eval_path)
    rule_bank_data = teacher.read_json(rule_bank)
    score = teacher.compute_score(trace, evaluation)
    analysis = teacher.analyze_failures(trace, evaluation, rule_bank_data)
    report = teacher.render_report(trace, evaluation, score, analysis)
    write_json(analysis_dir / "score.json", score)
    write_json(analysis_dir / "analysis.json", analysis)
    write_json(analysis_dir / "evaluation.json", evaluation)
    write_text(analysis_dir / "OPTIMIZATION_REPORT.md", report)
    return {"score": score, "analysis": analysis, "evaluation": evaluation}


def summarize_suite(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not results:
        return {"avg_score": 0.0, "pass_rate": 0.0, "task_count": 0}
    totals = [float(r["score"].get("total", 0.0)) for r in results]
    passed = [bool(r.get("evaluation", {}).get("valid")) for r in results]
    by_category: Dict[str, List[float]] = {}
    for r in results:
        by_category.setdefault(r["task"]["category_id"], []).append(float(r["score"].get("total", 0.0)))
    return {
        "task_count": len(results),
        "avg_score": round(sum(totals) / len(totals), 4),
        "min_score": round(min(totals), 4),
        "max_score": round(max(totals), 4),
        "pass_rate": round(sum(passed) / len(passed), 4),
        "by_category": {
            cat: {
                "count": len(vals),
                "avg_score": round(sum(vals) / len(vals), 4),
            }
            for cat, vals in sorted(by_category.items())
        },
    }


def run_suite(
    args: argparse.Namespace,
    tasks: Sequence[Dict[str, Any]],
    rule_bank: Path,
    suite_dir: Path,
    suite_name: str,
) -> Dict[str, Any]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    for idx, task in enumerate(tasks, 1):
        task_dir = suite_dir / f"{idx:02d}_{task['problem_id']}"
        work_dir = task_dir / "run"
        analysis_dir = task_dir / "analysis"
        log_path = task_dir / "student.log"
        if args.skip_existing and (analysis_dir / "score.json").exists():
            score = read_json(analysis_dir / "score.json")
            analysis = read_json(analysis_dir / "analysis.json")
            evaluation = read_json(analysis_dir / "evaluation.json")
        else:
            print(f"[{suite_name}] {idx}/{len(tasks)} {task['problem_id']} {task['category_id']}", flush=True)
            run_student_task(args, task, rule_bank, work_dir, log_path)
            analyzed = analyze_task(rule_bank, work_dir, analysis_dir, args.max_new_rules)
            score = analyzed["score"]
            analysis = analyzed["analysis"]
            evaluation = analyzed["evaluation"]
        results.append({
            "task": task,
            "score": score,
            "analysis": analysis,
            "evaluation": evaluation,
            "dir": str(task_dir),
        })
    summary = summarize_suite(results)
    write_json(suite_dir / "suite_results.json", {"summary": summary, "results": results})
    return {"summary": summary, "results": results}


def aggregate_candidate_rule_bank(
    current_rule_bank: Path,
    suite_results: Sequence[Dict[str, Any]],
    max_new_rules: int,
) -> Tuple[Path, Dict[str, Any]]:
    current = read_json(current_rule_bank)
    existing = {r.get("id") for r in current.get("rules", [])}
    candidates: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {}
    for result in suite_results:
        for rule in result["analysis"].get("proposed_rules", []):
            if not rule.get("anti_cheat_passed"):
                continue
            if rule["id"] in existing:
                continue
            candidates.setdefault(rule["id"], rule)
            counts[rule["id"]] = counts.get(rule["id"], 0) + 1

    ranked = sorted(candidates.values(), key=lambda r: (-counts.get(r["id"], 0), -int(r.get("priority", 0)), r["id"]))
    added = []
    next_bank = json.loads(json.dumps(current, ensure_ascii=False))
    for rule in ranked[:max_new_rules]:
        new_rule = dict(rule)
        new_rule["status"] = "active"
        new_rule["support_count"] = counts.get(rule["id"], 0)
        new_rule.pop("anti_cheat_passed", None)
        new_rule.pop("anti_cheat_hits", None)
        next_bank.setdefault("rules", []).append(new_rule)
        added.append(new_rule)
    if added:
        next_bank["version"] = int(next_bank.get("version", 1)) + 1
    meta = {
        "added_rules": added,
        "candidate_counts": counts,
    }
    return Path(), {"rule_bank": next_bank, "meta": meta}


def render_curriculum_report(state: Dict[str, Any]) -> str:
    lines = [
        "# Prompt Loop Engineering Curriculum Report",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 配置",
        "",
        f"- seed: {state['config']['seed']}",
        f"- max_rounds: {state['config']['max_rounds']}",
        f"- train_size: {state['config']['train_size']}",
        f"- heldout_size: {state['config']['heldout_size']}",
        f"- max_new_rules: {state['config']['max_new_rules']}",
        f"- train_regression_tolerance: {state['config']['train_regression_tolerance']}",
        f"- heldout_min_delta: {state['config']['heldout_min_delta']}",
        "",
        "## 任务划分",
        "",
        "- 默认每个大轮重新随机抽取 train 与 held-out；同一大轮内二者不重叠。",
        f"- fixed_split: {state['config'].get('fixed_split', False)}",
        "",
        "## 大轮结果",
        "",
    ]
    for round_state in state.get("rounds", []):
        lines.append(f"### Round {round_state['round']}")
        split = round_state.get("split", {})
        if split:
            lines.append("- train_tasks: " + ", ".join(t["problem_id"] for t in split.get("train", [])))
            lines.append("- heldout_tasks: " + ", ".join(t["problem_id"] for t in split.get("heldout", [])))
        lines.append(f"- train_current_avg: {round_state['train_current']['avg_score']}")
        lines.append(f"- train_candidate_avg: {round_state['train_candidate']['avg_score']}")
        lines.append(f"- heldout_current_avg: {round_state['heldout_current']['avg_score']}")
        lines.append(f"- heldout_candidate_avg: {round_state['heldout_candidate']['avg_score']}")
        lines.append(f"- accepted: {round_state['accepted']}")
        if round_state.get("stop_reason"):
            lines.append(f"- stop_reason: {round_state['stop_reason']}")
        added = round_state.get("added_rules", [])
        if added:
            lines.append("- added_rules: " + ", ".join(r["id"] for r in added))
        else:
            lines.append("- added_rules: none")
        lines.append("")
    lines.extend([
        "## 最终状态",
        "",
        f"- stopped: {state.get('stopped', False)}",
        f"- stop_reason: {state.get('stop_reason', '')}",
        f"- final_rule_bank: {state.get('final_rule_bank', '')}",
    ])
    return "\n".join(lines)


def run_curriculum(args: argparse.Namespace) -> int:
    experiment_root = resolve_workspace_path(args.experiment_root)
    if args.experiment_name:
        run_dir = experiment_root / args.experiment_name
    else:
        run_dir = experiment_root / datetime.now().strftime("curriculum_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = resolve_workspace_path(args.dataset_root)
    manifest_path = resolve_workspace_path(args.manifest)
    categories = [c for c in args.categories.split(",") if c]
    current_rule_bank = run_dir / "rule_bank_round0.json"
    copy_json(resolve_workspace_path(args.rule_bank), current_rule_bank)

    state: Dict[str, Any] = {
        "config": vars(args),
        "splits": [],
        "rounds": [],
        "stopped": False,
        "stop_reason": "",
        "final_rule_bank": str(current_rule_bank),
    }
    write_json(run_dir / "state.json", state)

    for round_idx in range(args.max_rounds):
        round_dir = run_dir / f"round_{round_idx:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        split_seed = args.seed if args.fixed_split else args.seed + round_idx
        split = select_tasks(
            manifest_path=manifest_path,
            dataset_root=dataset_root,
            categories=categories,
            train_size=args.train_size,
            heldout_size=args.heldout_size,
            seed=split_seed,
        )
        write_json(round_dir / "selected_tasks.json", split)
        state["splits"].append({"round": round_idx, **split})
        print(f"[curriculum] round {round_idx} current rule bank: {current_rule_bank}", flush=True)

        train_current = run_suite(args, split["train"], current_rule_bank, round_dir / "train_current", "train_current")
        _, candidate_bundle = aggregate_candidate_rule_bank(current_rule_bank, train_current["results"], args.max_new_rules)
        candidate_rule_bank = round_dir / "rule_bank_candidate.json"
        write_json(candidate_rule_bank, candidate_bundle["rule_bank"])
        write_json(round_dir / "candidate_rule_meta.json", candidate_bundle["meta"])
        added_rules = candidate_bundle["meta"]["added_rules"]

        if not added_rules:
            state["stopped"] = True
            state["stop_reason"] = "no_new_general_rules"
            round_state = {
                "round": round_idx,
                "split": split,
                "train_current": train_current["summary"],
                "train_candidate": train_current["summary"],
                "heldout_current": {"avg_score": None},
                "heldout_candidate": {"avg_score": None},
                "accepted": False,
                "added_rules": [],
                "stop_reason": state["stop_reason"],
            }
            state["rounds"].append(round_state)
            break

        train_candidate = run_suite(args, split["train"], candidate_rule_bank, round_dir / "train_candidate", "train_candidate")
        train_delta = train_candidate["summary"]["avg_score"] - train_current["summary"]["avg_score"]
        if train_delta < -abs(args.train_regression_tolerance):
            state["stopped"] = True
            state["stop_reason"] = "train_score_regressed_after_rules"
            round_state = {
                "round": round_idx,
                "split": split,
                "train_current": train_current["summary"],
                "train_candidate": train_candidate["summary"],
                "heldout_current": {"avg_score": None},
                "heldout_candidate": {"avg_score": None},
                "accepted": False,
                "added_rules": added_rules,
                "stop_reason": state["stop_reason"],
            }
            state["rounds"].append(round_state)
            break

        heldout_current = run_suite(args, split["heldout"], current_rule_bank, round_dir / "heldout_current", "heldout_current")
        heldout_candidate = run_suite(args, split["heldout"], candidate_rule_bank, round_dir / "heldout_candidate", "heldout_candidate")
        heldout_delta = heldout_candidate["summary"]["avg_score"] - heldout_current["summary"]["avg_score"]
        accepted = heldout_delta > args.heldout_min_delta
        stop_reason = ""
        if not accepted:
            state["stopped"] = True
            state["stop_reason"] = "heldout_score_did_not_improve"
            stop_reason = state["stop_reason"]
        else:
            accepted_bank = run_dir / f"rule_bank_round{round_idx + 1}.json"
            copy_json(candidate_rule_bank, accepted_bank)
            current_rule_bank = accepted_bank
            state["final_rule_bank"] = str(current_rule_bank)

        round_state = {
            "round": round_idx,
            "split": split,
            "train_current": train_current["summary"],
            "train_candidate": train_candidate["summary"],
            "heldout_current": heldout_current["summary"],
            "heldout_candidate": heldout_candidate["summary"],
            "train_delta": round(train_delta, 4),
            "heldout_delta": round(heldout_delta, 4),
            "accepted": accepted,
            "added_rules": added_rules,
            "stop_reason": stop_reason,
        }
        state["rounds"].append(round_state)
        write_json(run_dir / "state.json", state)
        write_text(run_dir / "CURRICULUM_REPORT.md", render_curriculum_report(state))
        if state["stopped"]:
            break

    write_json(run_dir / "state.json", state)
    write_text(run_dir / "CURRICULUM_REPORT.md", render_curriculum_report(state))
    print(json.dumps({
        "run_dir": str(run_dir),
        "stopped": state["stopped"],
        "stop_reason": state["stop_reason"],
        "final_rule_bank": state["final_rule_bank"],
        "rounds": len(state["rounds"]),
    }, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run finite-budget prompt-loop-engineering curriculum")
    parser.add_argument("--manifest", default="data/local_automl_or_tasks/TASK_MANIFEST.json")
    parser.add_argument("--dataset-root", default="data/local_automl_or_tasks")
    parser.add_argument("--categories", default="predict_then_optimize,tabular_ml,combinatorial_optimization,routing_network,scheduling_resource")
    parser.add_argument("--train-size", type=int, default=10)
    parser.add_argument("--heldout-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260702)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--max-new-rules", type=int, default=3)
    parser.add_argument("--train-regression-tolerance", type=float, default=0.0)
    parser.add_argument("--heldout-min-delta", type=float, default=0.0)
    parser.add_argument("--rule-bank", default="prompt_loop_engineering/prompts/rule_bank.json")
    parser.add_argument("--base-prompt", default="prompt_loop_engineering/prompts/base_student_prompt.md")
    parser.add_argument("--experiment-root", default="prompt_loop_engineering/experiments")
    parser.add_argument("--experiment-name", default="")
    parser.add_argument("--student-python", default="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python")
    parser.add_argument("--solution-python", default="/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python")
    parser.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=4500)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--code-timeout", type=int, default=180)
    parser.add_argument("--task-timeout", type=int, default=900)
    parser.add_argument("--set-vllm-env", action="store_true", default=True)
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--fixed-split", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    return run_curriculum(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
