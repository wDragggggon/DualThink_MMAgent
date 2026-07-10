#!/usr/bin/env python3
"""Build short, executed SFT-1 trajectories for the four-action protocol."""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from jsonschema import Draft202012Validator

from sft_runtime import execute_action
from teacher_templates import (
    checker_code,
    profile_code,
    report_content,
    solution_code,
    solution_markers,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_ROOT = PROJECT_ROOT / "data/local_automl_or_tasks"
DEFAULT_OUTPUT = PROJECT_ROOT / "agentic_training/data/sft1"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "agentic_training/prompts/system_prompt.md"
ACTION_SCHEMA = json.loads(
    (PROJECT_ROOT / "agentic_training/schemas/action.schema.json").read_text(encoding="utf-8")
)
ACTION_VALIDATOR = Draft202012Validator(ACTION_SCHEMA)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_system_prompt() -> str:
    text = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    if text.startswith("# System Prompt"):
        text = text.split("\n", 1)[1].strip()
    return text


def message_row(sample: Dict[str, Any], system_prompt: str) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(sample["input"], ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(sample["output"], ensure_ascii=False)},
        ]
    }


def dataset_readme(manifest: Dict[str, Any]) -> str:
    return f"""# SFT-1 Executed Short Trajectories

本目录包含从 60 道公开任务中真实执行得到的短轨迹数据。

- 任务数：{manifest['task_count']}
- 原始微轨迹：{manifest['trajectory_count']}
- SFT 样本：{manifest['sample_count']}
- 单条轨迹最多步骤：{manifest['max_steps_per_trajectory']}
- 训练/验证/测试：{manifest['split_sample_counts']['train']} / {manifest['split_sample_counts']['valid']} / {manifest['split_sample_counts']['test']}

文件：

- `trajectories.jsonl`：包含 setup、每步输入输出和真实环境结果的审计轨迹。
- `samples.jsonl`：符合项目 schema 的规范 next-action 样本。
- `splits/*.jsonl`：按 task_id 隔离的规范样本。
- `messages/*.jsonl`：可直接用于 chat/messages SFT 的三角色格式。
- `by_action/*.jsonl`：按 code/read/edit/run/report 切分。

`messages` 中 user 常规只包含 `problem/current_summary/latest_obs`，错误修复 edit 轮次才额外包含 `source_context`；assistant 只包含 `think/action/memory_update`。真实轨迹首轮 summary/obs 为 `null`，且没有源码字段。

任务与评测严格分离：`problems.jsonl` 是模型可见的纯题目；`evaluation/benchmark_refs.jsonl` 只供 evaluator 使用，不能进入训练消息或推理上下文。

训练时只使用 `messages/train.jsonl` 更新参数，用 `messages/valid.jsonl` 选择 checkpoint，`messages/test.jsonl` 只做最终评估。应对 system/user token 关闭 loss，只监督 assistant token；不要把相邻样本拼成伪造的长对话。

重新生成：

```bash
python3 agentic_training/scripts/build_sft1.py --workers 4 --augmentations 3
```
"""


def fixed_split(records: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    by_category: Dict[str, List[str]] = {}
    for row in records:
        by_category.setdefault(row["category_id"], []).append(row["problem_id"])
    result = {row["problem_id"]: "train" for row in records}
    # 60 tasks -> 54/3/3. With only three tasks per held-out split, every one
    # cannot cover all five categories; selection is deterministic and spread
    # across categories, while the first category contributes to both splits.
    valid_categories = {0, 1, 3}
    test_categories = {0, 2, 4}
    for category_index, (_, ids) in enumerate(sorted(by_category.items())):
        ids = sorted(ids)
        if category_index in valid_categories:
            result[ids[-2]] = "valid"
        if category_index in test_categories:
            result[ids[-1]] = "test"
    return result


def pure_problem(problem: Dict[str, Any]) -> Dict[str, Any]:
    """Remove evaluator-related instructions from the model-visible problem."""
    cleaned = copy.deepcopy(problem)
    notes = [
        note
        for note in cleaned.get("notes", [])
        if "benchmark" not in note.lower() and "private" not in note.lower()
    ]
    if notes:
        cleaned["notes"] = notes
    else:
        cleaned.pop("notes", None)
    return cleaned


def benchmark_reference(task_dir: Path, problem_id: str) -> Dict[str, Any]:
    benchmark_path = task_dir / "benchmark/benchmark.json"
    return {
        "task_id": problem_id,
        "benchmark_path": str(benchmark_path.relative_to(PROJECT_ROOT)),
        "benchmark": read_json(benchmark_path),
    }


def file_spec(path: str, description: str) -> Dict[str, str]:
    return {"path": path, "description": description}


def teacher_output(
    action: Dict[str, Any],
    plan: str,
    config: str,
    state: str,
    files: Sequence[Dict[str, str]],
    initialize_from: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    memory_update: Dict[str, Any] = {
        "state": state,
        "files": [copy.deepcopy(item) for item in files],
    }
    if initialize_from is not None:
        memory_update["goal"] = initialize_from["task"]
        memory_update["hard_constraints"] = list(initialize_from["constraints"])
    output = {
        "think": {"plan": plan, "config": config},
        "action": action,
        "memory_update": memory_update,
    }
    errors = sorted(ACTION_VALIDATOR.iter_errors(output), key=lambda error: list(error.path))
    if errors:
        raise ValueError("invalid teacher output: " + "; ".join(error.message for error in errors))
    return output


def file_purpose(path: str) -> str:
    if path == "solve.py":
        return "读取题目数据、建立基线模型并生成提交文件的主解题脚本"
    if "profile" in path:
        return "使用 pandas 汇总字段、类型、缺失值和样例的数据画像脚本"
    if "check" in path:
        return "检查提交文件结构与题目硬约束的独立自检脚本"
    if path.endswith("report.md"):
        return "汇总已执行方法、验证证据与局限的最终建模报告"
    if path.startswith("submission/"):
        return "由主解题脚本生成并用于提交的结果文件"
    return "本任务执行过程中使用的工作文件"


def append_state(previous: str, segment: str, max_chars: int = 2800) -> str:
    parts = [part for part in previous.splitlines() if part.strip()]
    parts.append(segment.strip())
    while len("\n".join(parts)) > max_chars and len(parts) > 1:
        parts.pop(0)
    return "\n".join(parts)[-max_chars:]


def _last_nonempty_line(text: str) -> str:
    return next(
        (line.strip() for line in reversed(text.splitlines()) if line.strip()),
        "未提供错误原文",
    )


def _observation_core(observation: Dict[str, Any]) -> str:
    results = observation["results"]
    if not observation["ok"]:
        return "失败；stderr: " + _last_nonempty_line(results.get("stderr", ""))
    stdout = results.get("stdout", "").strip()
    if not stdout:
        return "成功"
    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError:
        line = _last_nonempty_line(stdout)
        return "成功；stdout: " + (line[:220] + ("..." if len(line) > 220 else ""))
    if isinstance(parsed, list):
        parts = []
        for item in parsed[:5]:
            if isinstance(item, dict) and "file" in item:
                detail = item["file"]
                if "rows" in item:
                    detail += f"({item['rows']}行)"
                parts.append(detail)
        return "成功；stdout: " + ("，".join(parts) if parts else f"JSON 列表 {len(parsed)} 项")
    compact = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    return "成功；stdout: " + compact[:260] + ("..." if len(compact) > 260 else "")


def update_summary(
    summary: Dict[str, Any] | None,
    output: Dict[str, Any],
    observation: Dict[str, Any],
    files_changed: Sequence[str],
    descriptions: Dict[str, str],
    step_number: int,
) -> Dict[str, Any]:
    memory = output["memory_update"]
    if summary is None:
        if "goal" not in memory or "hard_constraints" not in memory:
            raise ValueError("the first model output must initialize goal and hard_constraints")
        updated = {
            "goal": memory["goal"],
            "hard_constraints": list(memory["hard_constraints"]),
            "state": "",
            "files": [],
        }
    else:
        updated = copy.deepcopy(summary)
    action_type = output["action"]["type"]
    state_segment = (
        f"[步骤 {step_number}] {memory['state']} "
        f"环境结果：{action_type} {_observation_core(observation)}。"
    )
    updated["state"] = append_state(updated["state"], state_segment)

    registry = {item["path"]: item for item in updated["files"]}
    for path in sorted(files_changed):
        if path.startswith("test/") or "__pycache__" in path:
            continue
        registry[path] = {
            "path": path,
            "description": descriptions.get(
                path, registry.get(path, {}).get("description", file_purpose(path))
            ),
        }
    updated["files"] = [registry[path] for path in sorted(registry)]
    return updated


def make_task_workspace(task_dir: Path, root: Path) -> Path:
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    shutil.copytree(task_dir / "test", workspace / "test")
    return workspace


def execute_public_action(
    workspace: Path, action: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[str], Dict[str, Any] | None]:
    execution = execute_action(workspace, action)
    files_changed = list(execution.pop("_files_changed", []))
    source_context = execution.pop("_source_context", None)
    return execution, files_changed, source_context


def run_trajectory(
    task_dir: Path,
    problem: Dict[str, Any],
    category: str,
    split: str,
    scenario: str,
    setup: Sequence[Tuple[Dict[str, Any], bool]],
    outputs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    trajectory_id = f"{problem['problem_id']}_{scenario}"
    with tempfile.TemporaryDirectory(prefix=f"sft_{trajectory_id}_") as temp_dir:
        workspace = make_task_workspace(task_dir, Path(temp_dir))
        summary: Dict[str, Any] | None = None
        latest_obs: Dict[str, Any] | None = None
        source_context: Dict[str, Any] | None = None
        descriptions: Dict[str, str] = {}
        setup_events = []
        for turn_id, (output, expected_ok) in enumerate(setup):
            model_input = {
                "problem": copy.deepcopy(problem),
                "current_summary": copy.deepcopy(summary),
                "latest_obs": copy.deepcopy(latest_obs),
            }
            if source_context is not None:
                model_input["source_context"] = copy.deepcopy(source_context)
            descriptions.update({
                item["path"]: item["description"]
                for item in output["memory_update"]["files"]
            })
            observation, files_changed, read_context = execute_public_action(
                workspace, output["action"]
            )
            setup_events.append({
                "turn_id": turn_id,
                "input": model_input,
                "output": output,
                "environment_result": observation,
            })
            if observation["ok"] != expected_ok:
                raise RuntimeError(
                    f"{trajectory_id} setup expected ok={expected_ok}, got {observation['ok']}: {observation}"
                )
            summary = update_summary(
                summary,
                output,
                observation,
                files_changed,
                descriptions,
                turn_id + 1,
            )
            if output["action"]["type"] == "read" and observation["ok"]:
                source_context = copy.deepcopy(read_context)
            else:
                latest_obs = observation
                if output["action"]["type"] == "edit":
                    source_context = None

        steps = []
        for offset, output in enumerate(outputs):
            turn_id = len(setup_events) + offset
            model_input = {
                "problem": copy.deepcopy(problem),
                "current_summary": copy.deepcopy(summary),
                "latest_obs": copy.deepcopy(latest_obs),
            }
            if source_context is not None:
                model_input["source_context"] = copy.deepcopy(source_context)
            descriptions.update({
                item["path"]: item["description"]
                for item in output["memory_update"]["files"]
            })
            observation, files_changed, read_context = execute_public_action(
                workspace, output["action"]
            )
            if not observation["ok"]:
                raise RuntimeError(f"{trajectory_id} teacher action failed: {observation}")
            steps.append({
                "turn_id": turn_id,
                "input": model_input,
                "output": output,
                "environment_result": observation,
            })
            summary = update_summary(
                summary,
                output,
                observation,
                files_changed,
                descriptions,
                turn_id + 1,
            )
            if output["action"]["type"] == "read" and observation["ok"]:
                source_context = copy.deepcopy(read_context)
            else:
                latest_obs = observation
                if output["action"]["type"] == "edit":
                    source_context = None

        return {
            "trajectory_id": trajectory_id,
            "task_id": problem["problem_id"],
            "category": category,
            "split": split,
            "scenario": scenario,
            "setup_events": setup_events,
            "steps": steps,
            "terminal_status": "completed",
        }


def profile_output(path: str, kind: str, problem: Dict[str, Any]) -> Dict[str, Any]:
    focus = (
        "文件名、行列数、字段、数据类型、缺失量和前两行样例"
        if kind == "schema"
        else "重复行、逐列缺失量和数值字段范围"
    )
    config = (
        "使用 pandas.read_csv；head_rows=2；输出 rows、columns、dtypes、missing_cells 和 head，JSON 使用 ensure_ascii=False。"
        if kind == "schema"
        else "使用 pandas.read_csv；输出 duplicate_rows、missing_by_column、numeric_columns、numeric_min 和 numeric_max，JSON 使用 ensure_ascii=False。"
    )
    return teacher_output(
        {"type": "code", "path": path, "content": profile_code(kind)},
        f"先检查公开数据而不直接编写求解器：创建 {path}，逐个读取 test/data 下的 CSV，并输出{focus}。",
        config,
        f"已根据题目提炼目标和硬约束；本轮创建 {path} 用于获取真实数据结构，随后应运行并据结果规划建模步骤。",
        [file_spec(path, file_purpose(path))],
        initialize_from=problem,
    )


def run_output(path: str) -> Dict[str, Any]:
    return teacher_output(
        {"type": "run", "cmd": f"python {path}"},
        f"环境已确认 {path} 存在；现在执行它，并根据退出码与原始 stdout/stderr 决定下一步。",
        f"cmd=python {path}；关注 exit_code、stdout 和 stderr；运行资源由 harness 统一控制。",
        f"本轮执行 {path}；下一轮必须依据真实观测判断数据结构、修复错误或检查产物。",
        [],
    )


def solution_output(
    path: str,
    content: str,
    category: str,
    problem: Dict[str, Any],
) -> Dict[str, Any]:
    method = {
        "predict_then_optimize": "按 SKU 近期销量和未来特征形成非负预测，再在预算、库容和单品上限内分配整数订购量",
        "tabular_ml": "识别目标列和训练/预测表，编码混合特征并训练小规模树模型生成规定字段",
        "combinatorial_optimization": "读取候选项与资源限制，先满足强制和覆盖要求，再按收益资源比构造可行解",
        "routing_network": "读取节点、需求和车辆容量，构造从仓库出发并返回的容量可行路线",
        "scheduling_resource": "读取工序顺序、机器和持续时间，按前序完成时间与机器可用时间生成无冲突排程",
    }[category]
    def constant(name: str) -> str:
        match = re.search(rf"(?m)^{name} = (.+)$", content)
        return match.group(1).strip().strip('"') if match else "未设置"

    configs = {
        "predict_then_optimize": f"需求基线使用最近 WINDOW={constant('WINDOW')} 天均值，促销增幅为 0.10；订购量取非负整数，按单位毛利排序，在预算、库容和单品上限内贪心分配；SEED={constant('SEED')}。",
        "tabular_ml": f"类别特征 one-hot 且保留缺失类别；数值缺失先用中位数再填 0；随机森林 n_estimators={constant('N_TREES')}，分类 max_depth=6、回归 max_depth=8，random_state={constant('SEED')}。",
        "combinatorial_optimization": f"先加入 must_choose 和最低组别覆盖，再按收益/资源综合比贪心扩展；RISK_WEIGHT={constant('RISK_WEIGHT')}，SEED={constant('SEED')}；每次加入前复核预算、人力、空间和平均风险。",
        "routing_network": f"客户排序规则 ORDER_RULE={constant('ORDER_RULE')}，逐车按 capacity 构造路线；每趟以 DEPOT 开始和结束；SEED={constant('SEED')}。",
        "scheduling_resource": f"工件排序规则 ORDER_RULE={constant('ORDER_RULE')}；每道工序 start=max(前序结束,机器可用时间)，使用题目 machine_id 和 duration；SEED={constant('SEED')}。",
    }
    declared_files = [file_spec(path, file_purpose(path))]
    declared_files.extend(
        file_spec(item["path"], item.get("description", file_purpose(item["path"])))
        for item in problem["required_outputs"]
        if item["path"] != "submission/report.md"
    )
    return teacher_output(
        {"type": "code", "path": path, "content": content},
        f"数据画像已经返回真实字段，本轮据此创建 {path}：{method}；只实现可运行基线，暂不生成报告。",
        configs[category],
        f"已根据画像选择基础方法并创建 {path}；下一步运行它，先检查执行和输出文件，再决定是否修复或自检。",
        declared_files,
    )


def checker_output(path: str, content: str) -> Dict[str, Any]:
    return teacher_output(
        {"type": "code", "path": path, "content": content},
        f"主程序已经成功生成结果，但这不足以证明任务完成；创建 {path}，只检查提交文件结构完整性和题目硬约束。",
        "读取 test/test.json、test/data 与 submission；检查必需文件、字段、非空、有限数值和可计算硬约束；errors 为空时 exit_code=0，否则 exit_code=1。",
        f"本轮创建 {path} 用于独立自检；下一步运行它，并根据真实检查结果决定修复还是报告。",
        [file_spec(path, file_purpose(path))],
    )


def read_output(path: str, reason: str) -> Dict[str, Any]:
    return teacher_output(
        {"type": "read", "paths": [path]},
        f"最新观测表明{reason}，summary 的文件描述将 {path} 标为相关实现；修改前先读取当前完整源码，不能根据报错猜测代码内容。",
        f"paths=[{path}]；只读取这一份相关源码，不执行命令也不修改文件。",
        f"{reason}尚未解决；本轮读取 {path}，下一步应同时依据原始错误观测和 source_context 修改源码。",
        [],
    )


def edit_content_output(path: str, content: str, reason: str) -> Dict[str, Any]:
    return teacher_output(
        {"type": "edit", "path": path, "content": content},
        f"source_context 已提供 {path} 的当前源码；结合仍保留的错误或质量观测，修复{reason}并提交修改后的完整文件。",
        f"完整重写 {path}；只修复{reason}并保留无关逻辑；修改后重新执行原命令验证。",
        f"本轮根据源码和观测修改 {path} 的{reason}；下一步重新运行并用新环境结果验证。",
        [file_spec(path, file_purpose(path))],
    )


def report_output(problem: Dict[str, Any], category: str) -> Dict[str, Any]:
    path = "submission/report.md"
    return teacher_output(
        {"type": "report", "path": path, "content": report_content(problem, category)},
        "主程序与自检脚本都已成功执行，可以基于现有证据生成最终报告。",
        "报告包含方法、关键参数、已生成文件、结构与硬约束检查结果和局限；只引用已有运行证据。",
        "本轮写入最终报告并结束任务。",
        [file_spec(path, file_purpose(path))],
    )


def inspection_setup(problem: Dict[str, Any], kind: str = "schema") -> List[Tuple[Dict[str, Any], bool]]:
    path = f".agent/profile_{kind}.py"
    return [
        (profile_output(path, kind, problem), True),
        (run_output(path), True),
    ]


def build_task_trajectories(record: Dict[str, Any], split: str) -> List[Dict[str, Any]]:
    task_dir = TASK_ROOT / "problems" / record["problem_id"]
    problem = pure_problem(read_json(task_dir / "test/test.json"))
    category = record["category_id"]
    base = solution_code(category, 0)
    alternate = solution_code(category, 1)
    markers = solution_markers(category, 0)
    checker = checker_code(category)
    trajectories: List[Dict[str, Any]] = []

    for kind in ("schema", "quality"):
        path = f".agent/profile_{kind}.py"
        trajectories.append(run_trajectory(
            task_dir, problem, category, split, f"profile_{kind}", [],
            [profile_output(path, kind, problem), run_output(path)],
        ))

    for name, content in (("primary", base), ("alternate", alternate)):
        trajectories.append(run_trajectory(
            task_dir, problem, category, split, f"baseline_{name}", inspection_setup(problem),
            [solution_output("solve.py", content, category, problem), run_output("solve.py")],
        ))

    missing_name = "missing_" + markers["input_name"]
    input_bug = base.replace(f'"{markers["input_name"]}"', f'"{missing_name}"', 1)
    trajectories.append(run_trajectory(
        task_dir, problem, category, split, "repair_input_path",
        inspection_setup(problem) + [
            (solution_output("solve.py", input_bug, category, problem), True),
            (run_output("solve.py"), False),
        ],
        [
            read_output("solve.py", "run 因输入文件不存在而失败"),
            edit_content_output("solve.py", base, "输入文件名错误"),
        ],
    ))

    wrong_output = "wrong_" + markers["output_name"]
    output_bug = base.replace(f'"{markers["output_name"]}"', f'"{wrong_output}"', 1)
    trajectories.append(run_trajectory(
        task_dir, problem, category, split, "repair_output_path",
        inspection_setup(problem) + [
            (solution_output("solve.py", output_bug, category, problem), True),
            (run_output("solve.py"), True),
            (checker_output(".agent/check_solution.py", checker), True),
            (run_output(".agent/check_solution.py"), False),
        ],
        [
            read_output("solve.py", "自检发现必需输出文件缺失"),
            edit_content_output("solve.py", base, "输出文件名错误"),
        ],
    ))

    broken = 'raise RuntimeError("主流程尚未实现")\n'
    broken_output = teacher_output(
        {"type": "code", "path": "solve.py", "content": broken},
        "尝试创建 solve.py，但当前实现仍是会直接报错的占位代码。",
        "solve.py 仅包含 raise RuntimeError('主流程尚未实现')；不读取数据、不训练模型，也不生成 submission。",
        "已创建占位 solve.py；下一步运行后需要依据 traceback 修复。",
        [file_spec("solve.py", file_purpose("solve.py"))],
    )
    trajectories.append(run_trajectory(
        task_dir, problem, category, split, "repair_full_rewrite",
        inspection_setup(problem) + [
            (broken_output, True),
            (run_output("solve.py"), False),
        ],
        [
            read_output("solve.py", "run 显示主程序仍是占位报错"),
            edit_content_output("solve.py", alternate, "占位实现缺少可执行求解逻辑"),
        ],
    ))

    trajectories.append(run_trajectory(
        task_dir, problem, category, split, "self_check",
        inspection_setup(problem) + [
            (solution_output("solve.py", base, category, problem), True),
            (run_output("solve.py"), True),
        ],
        [checker_output(".agent/check_solution.py", checker), run_output(".agent/check_solution.py")],
    ))

    bad_checker = checker.replace('Path("test/data")', 'Path("test/data_missing")', 1)
    trajectories.append(run_trajectory(
        task_dir, problem, category, split, "repair_check_script",
        inspection_setup(problem) + [
            (solution_output("solve.py", base, category, problem), True),
            (run_output("solve.py"), True),
            (checker_output(".agent/check_solution.py", bad_checker), True),
            (run_output(".agent/check_solution.py"), False),
        ],
        [
            read_output(".agent/check_solution.py", "自检脚本读取了不存在的数据目录"),
            edit_content_output(".agent/check_solution.py", checker, "自检数据目录错误"),
        ],
    ))

    for scenario, find, replace, reason in (
        ("edit_tuning", markers["tune_find"], markers["tune_replace"], "基础参数调整"),
        ("edit_seed", markers["seed_find"], markers["seed_replace"], "随机种子调整"),
    ):
        broken_content = base.replace(
            find,
            'raise RuntimeError("配置项无效，需要读取源码修复")',
            1,
        )
        broken_output = teacher_output(
            {"type": "code", "path": "solve.py", "content": broken_content},
            f"尝试在 solve.py 中进行{reason}，但当前版本包含无效配置占位。",
            f"在原基线的{reason}位置注入 raise RuntimeError；其余数据读取、算法参数和输出路径保持不变，运行后应返回原始 traceback。",
            f"已创建包含错误{reason}的 solve.py；下一步运行并根据环境结果处理。",
            [file_spec("solve.py", file_purpose("solve.py"))],
        )
        trajectories.append(run_trajectory(
            task_dir, problem, category, split, scenario,
            inspection_setup(problem) + [
                (broken_output, True),
                (run_output("solve.py"), False),
            ],
            [
                read_output("solve.py", f"run 因{reason}配置无效而失败"),
                edit_content_output("solve.py", base.replace(find, replace, 1), reason),
            ],
        ))

    trajectories.append(run_trajectory(
        task_dir, problem, category, split, "final_report",
        inspection_setup(problem) + [
            (solution_output("solve.py", base, category, problem), True),
            (run_output("solve.py"), True),
            (checker_output(".agent/check_solution.py", checker), True),
            (run_output(".agent/check_solution.py"), True),
        ],
        [report_output(problem, category)],
    ))
    return trajectories


def augment_output(output: Dict[str, Any], variant: int) -> Dict[str, Any]:
    result = copy.deepcopy(output)
    if variant == 1:
        replacements = (("先", "本轮先"), ("下一步", "随后"), ("检查", "核对"))
        for old, new in replacements:
            result["think"]["plan"] = result["think"]["plan"].replace(old, new, 1)
    elif variant == 2:
        replacements = (("创建", "生成"), ("运行", "执行"), ("真实", "实际"))
        for old, new in replacements:
            result["think"]["plan"] = result["think"]["plan"].replace(old, new, 1)
    ACTION_VALIDATOR.validate(result)
    return result


def trajectories_to_samples(trajectories: Sequence[Dict[str, Any]], augmentations: int) -> List[Dict[str, Any]]:
    samples = []
    for trajectory in trajectories:
        for step in trajectory["steps"]:
            for augmentation in range(augmentations):
                output = augment_output(step["output"], augmentation)
                sample_id = f"{trajectory['trajectory_id']}_turn_{step['turn_id']:02d}_aug_{augmentation}"
                samples.append({
                    "sample_id": sample_id,
                    "task_id": trajectory["task_id"],
                    "trajectory_id": trajectory["trajectory_id"],
                    "turn_id": step["turn_id"],
                    "input": step["input"],
                    "output": output,
                    "metadata": {
                        "action_type": output["action"]["type"],
                        "source": "executed_teacher",
                        "outcome": "success" if step["environment_result"]["ok"] else "error",
                        "scenario": trajectory["scenario"],
                        "split": trajectory["split"],
                        "augmentation": augmentation,
                    },
                })
    return samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--augmentations", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="Optional task limit for smoke tests.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    manifest = read_json(TASK_ROOT / "MANIFEST.json")
    records = list(manifest["problems"])
    splits = fixed_split(records)
    if args.limit is not None:
        records = records[: args.limit]

    trajectories: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(build_task_trajectories, record, splits[record["problem_id"]]): record
            for record in records
        }
        for index, future in enumerate(as_completed(futures), start=1):
            record = futures[future]
            task_rows = future.result()
            trajectories.extend(task_rows)
            print(f"[{index}/{len(records)}] {record['problem_id']} -> {len(task_rows)} trajectories", flush=True)

    trajectories.sort(key=lambda row: (row["task_id"], row["trajectory_id"]))
    samples = trajectories_to_samples(trajectories, args.augmentations)
    samples.sort(key=lambda row: row["sample_id"])

    if args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True)
    pure_problems = [
        pure_problem(read_json(TASK_ROOT / "problems" / record["problem_id"] / "test/test.json"))
        for record in sorted(records, key=lambda item: item["problem_id"])
    ]
    benchmark_refs = [
        benchmark_reference(
            TASK_ROOT / "problems" / record["problem_id"], record["problem_id"]
        )
        for record in sorted(records, key=lambda item: item["problem_id"])
    ]
    write_jsonl(args.output_root / "problems.jsonl", pure_problems)
    write_jsonl(args.output_root / "evaluation/benchmark_refs.jsonl", benchmark_refs)
    write_jsonl(args.output_root / "trajectories.jsonl", trajectories)
    write_jsonl(args.output_root / "samples.jsonl", samples)

    split_counts: Dict[str, int] = {}
    action_counts: Dict[str, int] = {}
    category_counts: Dict[str, int] = {}
    for split in ("train", "valid", "test"):
        rows = [row for row in samples if row["metadata"]["split"] == split]
        write_jsonl(args.output_root / "splits" / f"{split}.jsonl", rows)
        split_counts[split] = len(rows)
    for action_type in ("code", "read", "edit", "run", "report"):
        rows = [row for row in samples if row["metadata"]["action_type"] == action_type]
        write_jsonl(args.output_root / "by_action" / f"{action_type}.jsonl", rows)
        action_counts[action_type] = len(rows)
    for record in records:
        category_counts[record["category_id"]] = category_counts.get(record["category_id"], 0) + 1

    code_lengths = [
        len(row["output"]["action"]["content"].splitlines())
        for row in samples
        if "content" in row["output"]["action"]
    ]
    system_prompt = load_system_prompt()
    message_lengths = sorted(
        len(system_prompt)
        + len(json.dumps(row["input"], ensure_ascii=False))
        + len(json.dumps(row["output"], ensure_ascii=False))
        for row in samples
    )
    assistant_lengths = sorted(
        len(json.dumps(row["output"], ensure_ascii=False)) for row in samples
    )

    def length_stats(values: Sequence[int]) -> Dict[str, int]:
        return {
            "min": values[0],
            "median": values[len(values) // 2],
            "p95": values[int(len(values) * 0.95)],
            "max": values[-1],
        }

    dataset_manifest = {
        "name": "agentic_sft1_executed_short_trajectories",
        "version": "1.2",
        "task_count": len(records),
        "trajectory_count": len(trajectories),
        "sample_count": len(samples),
        "max_steps_per_trajectory": max(len(row["steps"]) for row in trajectories),
        "augmentations_per_state": args.augmentations,
        "split_sample_counts": split_counts,
        "action_sample_counts": action_counts,
        "category_task_counts": category_counts,
        "code_line_stats": {
            "min": min(code_lengths),
            "max": max(code_lengths),
            "mean": round(sum(code_lengths) / len(code_lengths), 2),
        },
        "message_char_stats": length_stats(message_lengths),
        "assistant_char_stats": length_stats(assistant_lengths),
        "source_tasks": "data/local_automl_or_tasks",
        "model_visible_problems": "problems.jsonl",
        "evaluator_only_benchmarks": "evaluation/benchmark_refs.jsonl",
        "private_benchmark_used_for_generation": False,
        "message_format_exported": True,
    }
    for split in ("train", "valid", "test"):
        rows = [row for row in samples if row["metadata"]["split"] == split]
        write_jsonl(
            args.output_root / "messages" / f"{split}.jsonl",
            (message_row(row, system_prompt) for row in rows),
        )
    write_json(args.output_root / "MANIFEST.json", dataset_manifest)
    (args.output_root / "README.md").write_text(dataset_readme(dataset_manifest), encoding="utf-8")
    print(json.dumps(dataset_manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
