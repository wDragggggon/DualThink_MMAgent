"""Command-line interface for standalone and batch TRACE evaluation."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .diagnostics import calibrate_replay_priorities
from .evaluator import evaluate_trajectory
from .judge import run_semantic_judge
from .pgrt import (
    calibrate_pgrt_priorities,
    pgrt_distribution,
    run_pgrt_teacher_diagnosis,
)
from .report import batch_summary, render_batch_markdown, render_markdown


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _probe_context(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    manifest = _read_json(path)
    return {
        "role": manifest.get("role"),
        "fold_id": manifest.get("fold_id"),
        "checkpoint_ref": manifest.get("checkpoint_ref"),
        "model": manifest.get("model"),
        "task_count": manifest.get("task_count"),
        "completed_count": manifest.get("completed_count"),
        "infrastructure_failure_count": manifest.get("infrastructure_failure_count"),
        "source_manifest_sha256": manifest.get("source_manifest_sha256"),
    }


def _resolve_inputs(
    *,
    session_dir: Path | None,
    trajectory_path: Path | None,
    workspace: Path | None,
    problem_path: Path | None,
) -> tuple[Path, Path | None, dict[str, Any] | None]:
    if session_dir is not None:
        trajectory_path = trajectory_path or session_dir / "trajectory.json"
        workspace = workspace or session_dir / "workspace"
    if trajectory_path is None:
        raise ValueError("必须提供 --session-dir 或 --trajectory")
    trajectory_path = trajectory_path.resolve()
    if not trajectory_path.is_file():
        raise FileNotFoundError(trajectory_path)
    workspace = workspace.resolve() if workspace and workspace.exists() else None
    problem: dict[str, Any] | None = None
    if problem_path:
        problem = _read_json(problem_path.resolve())
    elif session_dir and (session_dir / "runtime_state.json").is_file():
        state = _read_json(session_dir / "runtime_state.json")
        candidate = state.get("problem")
        if isinstance(candidate, dict):
            problem = candidate
    elif workspace and (workspace / "test/test.json").is_file():
        problem = _read_json(workspace / "test/test.json")
    return trajectory_path, workspace, problem


def _evaluate_one(
    trajectory_path: Path,
    workspace: Path | None,
    problem: dict[str, Any] | None,
    *,
    output_dir: Path,
    judge_base_url: str,
    judge_model: str,
    judge_api_key: str,
) -> dict[str, Any]:
    trajectory = _read_json(trajectory_path)
    report = evaluate_trajectory(trajectory, workspace=workspace, problem=problem)
    if judge_model:
        if not judge_base_url:
            raise ValueError("启用 --judge-model 时必须提供 --judge-base-url")
        semantic = run_semantic_judge(
            trajectory,
            report,
            problem=problem,
            workspace=workspace,
            base_url=judge_base_url,
            model=judge_model,
            api_key=judge_api_key,
        )
        report = evaluate_trajectory(
            trajectory,
            workspace=workspace,
            problem=problem,
            semantic_review=semantic,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "TRACE_EVALUATION.json", report)
    _write_json(output_dir / "replay_signal.json", report["replay_signal"])
    (output_dir / "TRACE_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def _pgrt_evaluate_one(
    trajectory_path: Path,
    workspace: Path | None,
    problem: dict[str, Any] | None,
    *,
    output_dir: Path,
    teacher_base_url: str,
    teacher_model: str,
    teacher_api_key: str,
) -> dict[str, Any]:
    trajectory = _read_json(trajectory_path)
    objective_report = evaluate_trajectory(
        trajectory,
        workspace=workspace,
        problem=problem,
    )
    signal = run_pgrt_teacher_diagnosis(
        trajectory,
        objective_report,
        problem=problem,
        workspace=workspace,
        base_url=teacher_base_url,
        model=teacher_model,
        api_key=teacher_api_key,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "TRACE_EVIDENCE.json", objective_report)
    _write_json(output_dir / "PGRT_SIGNAL.json", signal)
    return {
        "task_id": str(trajectory.get("task_id", "")),
        "trajectory": str(trajectory_path),
        "signal": signal,
        "output_dir": output_dir,
    }


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge-base-url", default="", help="可选 OpenAI 兼容语义 Judge 地址")
    parser.add_argument("--judge-model", default="", help="留空时只执行确定性评估")
    parser.add_argument("--judge-api-key", default="EMPTY")


def _add_teacher_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--teacher-base-url", required=True, help="OpenAI 兼容教师地址")
    parser.add_argument("--teacher-model", required=True, help="教师模型名")
    parser.add_argument("--teacher-api-key", default="EMPTY")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    single = sub.add_parser("evaluate", help="评估一条轨迹")
    single.add_argument("--session-dir", type=Path)
    single.add_argument("--trajectory", type=Path)
    single.add_argument("--workspace", type=Path)
    single.add_argument("--problem", type=Path)
    single.add_argument("--output-dir", type=Path)
    _add_common_arguments(single)

    batch = sub.add_parser("batch", help="递归评估目录中的 trajectory.json")
    batch.add_argument("--root", type=Path, required=True)
    batch.add_argument("--output-dir", type=Path, required=True)
    batch.add_argument(
        "--run-manifest",
        type=Path,
        help="可选 Harness RUN_MANIFEST.json；默认读取 root/RUN_MANIFEST.json",
    )
    batch.add_argument(
        "--priority-medium-rate",
        type=float,
        help="可选：错误桶达到该比例后标记为 medium；必须和 high 阈值一起提供",
    )
    batch.add_argument(
        "--priority-high-rate",
        type=float,
        help="可选：错误桶达到该比例后标记为 high；必须和 medium 阈值一起提供",
    )
    _add_common_arguments(batch)

    pgrt_single = sub.add_parser(
        "pgrt-evaluate",
        help="用 TRACE 客观证据和教师模型归因一条轨迹",
    )
    pgrt_single.add_argument("--session-dir", type=Path)
    pgrt_single.add_argument("--trajectory", type=Path)
    pgrt_single.add_argument("--workspace", type=Path)
    pgrt_single.add_argument("--problem", type=Path)
    pgrt_single.add_argument("--output-dir", type=Path)
    _add_teacher_arguments(pgrt_single)

    pgrt_batch = sub.add_parser(
        "pgrt-batch",
        help="并发教师归因并按 Fold 错误频率校准 PGRT 优先级",
    )
    pgrt_batch.add_argument("--root", type=Path, required=True)
    pgrt_batch.add_argument("--output-dir", type=Path, required=True)
    pgrt_batch.add_argument("--run-manifest", type=Path)
    pgrt_batch.add_argument("--teacher-concurrency", type=int, default=6)
    pgrt_batch.add_argument("--priority-medium-rate", type=float, default=0.05)
    pgrt_batch.add_argument("--priority-high-rate", type=float, default=0.15)
    _add_teacher_arguments(pgrt_batch)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        trajectory_path, workspace, problem = _resolve_inputs(
            session_dir=args.session_dir,
            trajectory_path=args.trajectory,
            workspace=args.workspace,
            problem_path=args.problem,
        )
        output_dir = args.output_dir or trajectory_path.parent / "trace"
        report = _evaluate_one(
            trajectory_path,
            workspace,
            problem,
            output_dir=output_dir,
            judge_base_url=args.judge_base_url,
            judge_model=args.judge_model,
            judge_api_key=args.judge_api_key,
        )
        print(json.dumps({
            "task_id": report["task_id"],
            "quality_passed": report["gates"]["quality_passed"],
            "objective_total": report["scores"]["objective_total"],
            "output_dir": str(output_dir),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "pgrt-evaluate":
        trajectory_path, workspace, problem = _resolve_inputs(
            session_dir=args.session_dir,
            trajectory_path=args.trajectory,
            workspace=args.workspace,
            problem_path=args.problem,
        )
        output_dir = args.output_dir or trajectory_path.parent / "trace_pgrt"
        record = _pgrt_evaluate_one(
            trajectory_path,
            workspace,
            problem,
            output_dir=output_dir,
            teacher_base_url=args.teacher_base_url,
            teacher_model=args.teacher_model,
            teacher_api_key=args.teacher_api_key,
        )
        print(json.dumps({
            "task_id": record["task_id"],
            "signal": record["signal"],
            "output_dir": str(output_dir),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "pgrt-batch":
        if args.teacher_concurrency <= 0:
            raise ValueError("--teacher-concurrency must be positive")
        root = args.root.resolve()
        paths = sorted(root.rglob("trajectory.json"))
        records: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []

        def diagnose(path: Path) -> dict[str, Any]:
            session_dir = path.parent
            relative = session_dir.relative_to(root)
            resolved_path, workspace, problem = _resolve_inputs(
                session_dir=session_dir,
                trajectory_path=path,
                workspace=None,
                problem_path=None,
            )
            return _pgrt_evaluate_one(
                resolved_path,
                workspace,
                problem,
                output_dir=args.output_dir / relative,
                teacher_base_url=args.teacher_base_url,
                teacher_model=args.teacher_model,
                teacher_api_key=args.teacher_api_key,
            )

        with ThreadPoolExecutor(max_workers=args.teacher_concurrency) as pool:
            futures = {pool.submit(diagnose, path): path for path in paths}
            for future in as_completed(futures):
                path = futures[future]
                try:
                    records.append(future.result())
                except Exception as exc:
                    failures.append({"trajectory": str(path), "error": str(exc)[:1000]})
        records.sort(key=lambda item: (item["task_id"], item["trajectory"]))
        calibration = calibrate_pgrt_priorities(
            [record["signal"] for record in records],
            medium_rate=args.priority_medium_rate,
            high_rate=args.priority_high_rate,
        )
        for record in records:
            _write_json(record["output_dir"] / "PGRT_SIGNAL.json", record["signal"])
        run_manifest_path = args.run_manifest or root / "RUN_MANIFEST.json"
        distribution = pgrt_distribution(
            records,
            calibration,
            probe_context=_probe_context(run_manifest_path),
            failures=failures,
        )
        _write_json(args.output_dir / "PGRT_SKILL_DISTRIBUTION.json", distribution)
        repair_tasks = [
            {
                "task_id": record["task_id"],
                "trajectory": record["trajectory"],
                "skill": record["signal"]["skill"],
                "error": record["signal"]["error"],
                "priority": record["signal"]["priority"],
            }
            for record in records
            if record["signal"]["skill"] != "none"
            and record["signal"]["priority"] != "exclude"
        ]
        _write_json(args.output_dir / "PGRT_REPAIR_MANIFEST.json", {
            "version": "1.0",
            "mode": "pgrt_repair_check",
            "task_count": len(repair_tasks),
            "tasks": repair_tasks,
        })
        print(json.dumps(distribution, ensure_ascii=False, indent=2))
        return 1 if failures else 0

    reports: list[dict[str, Any]] = []
    report_outputs: list[Path] = []
    failures: list[dict[str, str]] = []
    paths = sorted(args.root.resolve().rglob("trajectory.json"))
    for trajectory_path in paths:
        session_dir = trajectory_path.parent
        relative = session_dir.relative_to(args.root.resolve())
        try:
            resolved_path, workspace, problem = _resolve_inputs(
                session_dir=session_dir,
                trajectory_path=trajectory_path,
                workspace=None,
                problem_path=None,
            )
            output_dir = args.output_dir / relative
            reports.append(_evaluate_one(
                resolved_path,
                workspace,
                problem,
                output_dir=output_dir,
                judge_base_url=args.judge_base_url,
                judge_model=args.judge_model,
                judge_api_key=args.judge_api_key,
            ))
            report_outputs.append(output_dir)
        except Exception as exc:
            failures.append({"trajectory": str(trajectory_path), "error": str(exc)[:1000]})
    calibration = calibrate_replay_priorities(
        reports,
        medium_rate=args.priority_medium_rate,
        high_rate=args.priority_high_rate,
    )
    for report, output_dir in zip(reports, report_outputs):
        validate_path = output_dir / "TRACE_EVALUATION.json"
        _write_json(validate_path, report)
        _write_json(output_dir / "replay_signal.json", report["replay_signal"])
        (output_dir / "TRACE_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    run_manifest_path = args.run_manifest or args.root.resolve() / "RUN_MANIFEST.json"
    context = _probe_context(run_manifest_path)
    summary = batch_summary(reports, failures, calibration, context)
    _write_json(args.output_dir / "TRACE_BATCH_SUMMARY.json", summary)
    _write_json(args.output_dir / "SKILL_BUCKET_DISTRIBUTION.json", {
        "version": "1.0",
        "probe_context": context,
        "evaluated": len(reports),
        "eligible_count": calibration["eligible_count"],
        "bucket_counts": summary["replay_bucket_counts"],
        "failure_bucket_rates": calibration["failure_bucket_rates"],
        "priorities": calibration["failure_bucket_priorities"],
        "calibrated": calibration["calibrated"],
        "thresholds": calibration["thresholds"],
    })
    (args.output_dir / "TRACE_BATCH_REPORT.md").write_text(
        render_batch_markdown(summary), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failures else 0
