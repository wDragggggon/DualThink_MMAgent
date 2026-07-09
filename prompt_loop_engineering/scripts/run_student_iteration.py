#!/usr/bin/env python3
"""Run one student iteration with prompt-loop-engineering prompt rules.

This runner stays inside prompt_loop_engineering/ but reuses the existing low-level
vLLM, code-execution, and evaluator helpers from data/run_qwen_loop_eval.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import run_qwen_loop_eval as base  # noqa: E402


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def active_rules_text(rule_bank_path: Path) -> str:
    rule_bank = base.read_json(rule_bank_path)
    rules = [r for r in rule_bank.get("rules", []) if r.get("status") == "active"]
    rules.sort(key=lambda r: int(r.get("priority", 0)), reverse=True)
    lines = ["通用技能规则："]
    for idx, rule in enumerate(rules, 1):
        lines.append(f"{idx}. {rule['rule']}")
    return "\n".join(lines)


def build_prompt(problem_dir: Path, work_dir: Path, base_prompt_path: Path, rule_bank_path: Path) -> str:
    test_json = base.read_json(work_dir / "test" / "test.json")
    previews = []
    for csv_path in sorted((work_dir / "test" / "data").glob("*.csv")):
        previews.append(base.csv_preview(csv_path))
    return f"""
{read_text(base_prompt_path)}

{active_rules_text(rule_bank_path)}

test.json:
{json.dumps(test_json, ensure_ascii=False, indent=2)}

CSV 预览:
{chr(10).join(previews)}
""".strip()


def run(args: argparse.Namespace) -> int:
    problem_dir = Path(args.problem_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    base.prepare_workdir(problem_dir, work_dir, overwrite=args.overwrite)

    system_message = {
        "role": "system",
        "content": "你是严谨的代码型数学建模 Agent。你必须输出可运行 Python 代码。"
    }
    base_prompt = build_prompt(
        problem_dir=problem_dir,
        work_dir=work_dir,
        base_prompt_path=Path(args.base_prompt).resolve(),
        rule_bank_path=Path(args.rule_bank).resolve(),
    )
    feedback_text = ""

    trace: Dict[str, object] = {
        "problem_dir": str(problem_dir),
        "work_dir": str(work_dir),
        "model_path": args.model_path,
        "solution_python": args.solution_python,
        "rule_bank": str(Path(args.rule_bank).resolve()),
        "base_prompt": str(Path(args.base_prompt).resolve()),
        "steps": [],
    }

    if args.backend == "vllm":
        model = base.LocalQwenVLLM(
            args.model_path,
            args.max_new_tokens,
            args.max_model_len,
            args.gpu_memory_utilization,
        )
    else:
        model = base.LocalQwenTransformers(args.model_path, args.max_new_tokens)

    final_eval: Dict[str, object] = {"valid": False, "errors": ["loop did not run"]}

    for step in range(1, args.max_steps + 1):
        print(f"[student-loop] step {step}/{args.max_steps}: generating", flush=True)
        messages: List[Dict[str, str]] = [
            system_message,
            {"role": "user", "content": base_prompt + feedback_text},
        ]
        response = model.generate(messages)
        (work_dir / f"model_response_step_{step}.txt").write_text(response, encoding="utf-8")
        code = base.extract_python_code(response)
        step_record: Dict[str, object] = {
            "step": step,
            "response_chars": len(response),
            "has_code": code is not None,
        }
        if not code:
            feedback_text = "\n\n上次尝试失败：你的回复中没有可执行 Python 代码块。请只输出一个完整的 ```python 代码块。"
            step_record["feedback"] = feedback_text
            trace["steps"].append(step_record)
            continue

        print(f"[student-loop] step {step}: running code", flush=True)
        run_result = base.run_solution(work_dir, code, step, args.code_timeout, args.solution_python)
        eval_result = base.evaluate(problem_dir, work_dir)
        step_record["run_result"] = run_result
        step_record["eval_result"] = eval_result
        trace["steps"].append(step_record)
        final_eval = eval_result
        base.write_json(work_dir / "trace.json", trace)
        base.write_json(work_dir / "evaluation.json", final_eval)

        if run_result["returncode"] == 0 and eval_result.get("valid"):
            print("[student-loop] valid solution produced", flush=True)
            break

        feedback = {
            "message": "代码运行或测评未通过。请根据下面信息修正，并重新输出完整 Python 代码块。注意：优先保留上一轮已生成且结构正确的输出逻辑，只最小修改失败模块。",
            "run_result": run_result,
            "eval_result": eval_result,
        }
        feedback_text = "\n\n上次尝试失败反馈：\n" + json.dumps(feedback, ensure_ascii=False, indent=2)

    base.write_json(work_dir / "trace.json", trace)
    base.write_json(work_dir / "evaluation.json", final_eval)
    print(json.dumps({
        "work_dir": str(work_dir),
        "final_eval": final_eval,
    }, ensure_ascii=False, indent=2))
    return 0 if final_eval.get("valid") else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem-dir", default="data/local_automl_or_tasks/problems/LAO_001")
    parser.add_argument("--model-path", default=base.DEFAULT_MODEL)
    parser.add_argument("--work-dir", default="runs/prompt_loop_engineering_student")
    parser.add_argument("--rule-bank", default="prompt_loop_engineering/prompts/rule_bank.json")
    parser.add_argument("--base-prompt", default="prompt_loop_engineering/prompts/base_student_prompt.md")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=4500)
    parser.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--code-timeout", type=int, default=180)
    parser.add_argument("--solution-python", default=base.default_solution_python())
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

