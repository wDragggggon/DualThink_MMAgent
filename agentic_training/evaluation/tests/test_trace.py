from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentic_training.evaluation import (
    SKILL_BUCKETS,
    calibrate_replay_priorities,
    evaluate_trajectory,
    render_markdown,
    validate_trace_report,
)
from agentic_training.evaluation.cli import main


def event(turn: int, reason: str, action: dict, ok: bool, **results) -> dict:
    return {
        "turn_id": turn,
        "input": f"turn {turn}",
        "output": {"reason": reason, "action": action},
        "environment_result": {"action": action["type"], "ok": ok, "results": results},
        "files_changed": [],
    }


class TraceEvaluationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="trace_test_")
        self.root = Path(self.temp.name)
        self.workspace = self.root / "workspace"
        (self.workspace / "submission").mkdir(parents=True)
        self.problem = {
            "problem_id": "TRACE_TEST",
            "required_outputs": [
                {"path": "submission/results.csv", "fields": ["id", "result"]},
                {"path": "submission/report.md"},
            ],
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_clean_completed_trajectory_scores_full_marks(self) -> None:
        (self.workspace / "solve.py").write_text("print('ok')\n", encoding="utf-8")
        (self.workspace / "submission/results.csv").write_text("id,result\na,2\n", encoding="utf-8")
        (self.workspace / "submission/report.md").write_text("# 报告\n\n运行和检查通过。\n", encoding="utf-8")
        trajectory = {
            "trajectory_id": "clean",
            "task_id": "TRACE_TEST",
            "terminal_status": "completed",
            "quality_gate": {
                "passed": True,
                "required_artifacts": True,
                "public_validation": {"passed": True, "errors": []},
                "successful_runs": 1,
            },
            "invalid_attempts": [],
            "events": [
                event(0, "先写程序。", {
                    "type": "write", "path": "solve.py", "content": "print('ok')\n", "description": "主程序",
                }, True, stdout="created file: solve.py"),
                event(1, "执行程序验证。", {"type": "run", "cmd": "python solve.py"}, True, cmd="python solve.py", exit_code=0, stdout="检查通过"),
                event(2, "证据充分，可以结束。", {
                    "type": "finish", "path": "submission/report.md", "content": "# 报告\n运行通过。",
                }, True, stdout="written file: submission/report.md"),
            ],
        }
        report = evaluate_trajectory(trajectory, workspace=self.workspace, problem=self.problem)
        validate_trace_report(report)
        self.assertTrue(report["gates"]["quality_passed"])
        self.assertEqual(report["scores"]["objective_total"], 100.0)
        self.assertEqual(report["replay_signal"]["bucket"], "clean_success")
        self.assertEqual(report["replay_signal"]["priority"], "low")
        self.assertEqual(
            set(report["replay_signal"]),
            {"eligible", "bucket", "priority", "sample_type"},
        )
        self.assertEqual(len(SKILL_BUCKETS), 7)
        self.assertIn("TRACE 评估报告", render_markdown(report))

    def test_failure_chain_detects_misdiagnosis_and_repeated_read(self) -> None:
        (self.workspace / "solve.py").write_text(
            "def idf():\n    return 1\n\nidf = idf()\n",
            encoding="utf-8",
        )
        read_action = {"type": "read", "paths": ["solve.py"]}
        trajectory = {
            "trajectory_id": "failed",
            "task_id": "TRACE_TEST",
            "terminal_status": "max_turns",
            "quality_gate": {
                "passed": False,
                "required_artifacts": False,
                "public_validation": {"passed": False, "errors": ["缺少 results.csv"]},
                "successful_runs": 0,
            },
            "invalid_attempts": [],
            "events": [
                event(0, "先写程序。", {
                    "type": "write", "path": "solve.py", "content": "print('bad')\n", "description": "主程序",
                }, True, stdout="created file: solve.py"),
                event(1, "运行验证。", {"type": "run", "cmd": "python solve.py"}, False, cmd="python solve.py", exit_code=1, stderr="UnboundLocalError: local variable 'idf' referenced before assignment"),
                event(2, "已经定位成语法错误，需要读取源码。", read_action, True, stdout="source"),
                event(3, "仍需读取源码。", read_action, True, stdout="source"),
                event(4, "仍需读取源码。", read_action, True, stdout="source"),
            ],
        }
        report = evaluate_trajectory(trajectory, workspace=self.workspace, problem=self.problem)
        ids = [item["id"] for item in report["root_causes"]]
        self.assertIn("debugging.error_misdiagnosis", ids)
        self.assertIn("debugging.unrecovered_run_failure", ids)
        self.assertIn("tool.repeated_action_loop", ids)
        self.assertEqual(ids.count("debugging.error_misdiagnosis"), 1)
        self.assertEqual(report["evidence"]["max_repeat_streak"], 3)
        self.assertEqual(report["replay_signal"]["bucket"], "debugging")
        self.assertEqual(report["replay_signal"]["priority"], "pending")
        self.assertLess(report["scores"]["objective_total"], 50)

    def test_batch_priority_uses_failure_bucket_rate(self) -> None:
        reports = []
        for index in range(20):
            if index < 4:
                bucket = "debugging"
                sample_type = "repair_then_rerun"
            elif index == 4:
                bucket = "protocol"
                sample_type = "schema_correction"
            else:
                bucket = "clean_success"
                sample_type = "success_replay"
            reports.append({
                "replay_signal": {
                    "eligible": True,
                    "bucket": bucket,
                    "priority": "medium",
                    "sample_type": sample_type,
                }
            })

        calibration = calibrate_replay_priorities(
            reports,
            medium_rate=0.05,
            high_rate=0.15,
        )

        self.assertEqual(calibration["failure_bucket_rates"]["debugging"], 0.2)
        self.assertEqual(calibration["failure_bucket_rates"]["protocol"], 0.05)
        self.assertEqual(reports[0]["replay_signal"]["priority"], "high")
        self.assertEqual(reports[4]["replay_signal"]["priority"], "medium")
        self.assertEqual(reports[5]["replay_signal"]["priority"], "low")

    def test_batch_cli_persists_calibrated_priority(self) -> None:
        sessions = self.root / "sessions"
        for index in range(6):
            session = sessions / f"session_{index:02d}"
            workspace = session / "workspace"
            (workspace / "submission").mkdir(parents=True)
            (session / "runtime_state.json").write_text(
                json.dumps({"problem": self.problem}),
                encoding="utf-8",
            )
            if index == 0:
                trajectory = {
                    "trajectory_id": "failed_debugging",
                    "task_id": "TRACE_TEST",
                    "terminal_status": "max_turns",
                    "quality_gate": {
                        "passed": False,
                        "required_artifacts": False,
                        "public_validation": {"passed": False, "errors": ["missing"]},
                        "successful_runs": 0,
                    },
                    "invalid_attempts": [],
                    "events": [event(
                        0,
                        "运行失败，需要修复。",
                        {"type": "run", "cmd": "python solve.py"},
                        False,
                        cmd="python solve.py",
                        exit_code=1,
                        stderr="ValueError: bad input",
                    )],
                }
            else:
                (workspace / "submission/results.csv").write_text(
                    "id,result\na,2\n",
                    encoding="utf-8",
                )
                (workspace / "submission/report.md").write_text(
                    "# 报告\n\n运行通过。\n",
                    encoding="utf-8",
                )
                trajectory = {
                    "trajectory_id": f"clean_{index}",
                    "task_id": "TRACE_TEST",
                    "terminal_status": "completed",
                    "quality_gate": {
                        "passed": True,
                        "required_artifacts": True,
                        "public_validation": {"passed": True, "errors": []},
                        "successful_runs": 1,
                    },
                    "invalid_attempts": [],
                    "events": [event(
                        0,
                        "运行成功。",
                        {"type": "run", "cmd": "python solve.py"},
                        True,
                        cmd="python solve.py",
                        exit_code=0,
                        stdout="ok",
                    )],
                }
            (session / "trajectory.json").write_text(
                json.dumps(trajectory),
                encoding="utf-8",
            )

        output = self.root / "batch_output"
        code = main([
            "batch",
            "--root", str(sessions),
            "--output-dir", str(output),
            "--priority-medium-rate", "0.05",
            "--priority-high-rate", "0.15",
        ])

        self.assertEqual(code, 0)
        failed_signal = json.loads(
            (output / "session_00/replay_signal.json").read_text(encoding="utf-8")
        )
        self.assertEqual(failed_signal["priority"], "high")
        self.assertEqual(
            set(failed_signal),
            {"eligible", "bucket", "priority", "sample_type"},
        )
        distribution = json.loads(
            (output / "SKILL_BUCKET_DISTRIBUTION.json").read_text(encoding="utf-8")
        )
        self.assertTrue(distribution["calibrated"])
        self.assertEqual(distribution["priorities"]["debugging"], "high")

    def test_uncalibrated_batch_keeps_failures_pending(self) -> None:
        reports = [{
            "replay_signal": {
                "eligible": True,
                "bucket": "debugging",
                "priority": "pending",
                "sample_type": "repair_then_rerun",
            }
        }]

        calibration = calibrate_replay_priorities(reports)

        self.assertFalse(calibration["calibrated"])
        self.assertEqual(reports[0]["replay_signal"]["priority"], "pending")

    def test_semantic_strategy_candidate_routes_only_ambiguous_failure(self) -> None:
        trajectory = {
            "trajectory_id": "ambiguous",
            "task_id": "TRACE_TEST",
            "terminal_status": "max_turns",
            "quality_gate": {
                "passed": False,
                "required_artifacts": False,
                "public_validation": {"passed": False, "errors": ["missing"]},
                "successful_runs": 0,
            },
            "invalid_attempts": [],
            "events": [event(
                0,
                "选择当前方法。",
                {"type": "read", "paths": ["test/data/input.csv"]},
                True,
                stdout="preview",
            )],
        }
        dimensions = {
            key: {"score": 2, "reason": "第 0 轮没有进入可行求解。"}
            for key in (
                "problem_understanding",
                "strategy_quality",
                "error_diagnosis",
                "constraint_reasoning",
                "evidence_integrity",
            )
        }
        semantic = {
            "dimensions": dimensions,
            "diagnosis": {
                "bucket": "strategy",
                "confidence": 0.85,
                "evidence_turns": [0],
                "reason": "轨迹没有根据公开目标形成可执行求解策略。",
            },
            "findings": [],
            "root_cause_adjustments": [],
            "summary": "主要缺口是策略选择。",
        }

        report = evaluate_trajectory(
            trajectory,
            workspace=self.workspace,
            problem=self.problem,
            semantic_review=semantic,
        )

        validate_trace_report(report)
        self.assertEqual(report["root_causes"][0]["id"], "semantic.strategy")
        self.assertEqual(report["replay_signal"]["bucket"], "strategy")
        self.assertEqual(report["replay_signal"]["priority"], "pending")

    def test_high_confidence_semantic_candidate_does_not_rewrite_quality_gate(self) -> None:
        trajectory = {
            "trajectory_id": "public_pass_semantic_gap",
            "task_id": "TRACE_TEST",
            "terminal_status": "completed",
            "quality_gate": {
                "passed": True,
                "required_artifacts": True,
                "public_validation": {"passed": True, "errors": []},
                "successful_runs": 1,
            },
            "invalid_attempts": [],
            "events": [event(
                0,
                "运行当前求解。",
                {"type": "run", "cmd": "python solve.py"},
                True,
                cmd="python solve.py",
                exit_code=0,
                stdout="checks passed",
            )],
        }
        dimensions = {
            key: {"score": 3, "reason": "公开检查通过，但方法与目标不匹配。"}
            for key in (
                "problem_understanding",
                "strategy_quality",
                "error_diagnosis",
                "constraint_reasoning",
                "evidence_integrity",
            )
        }
        semantic = {
            "dimensions": dimensions,
            "diagnosis": {
                "bucket": "strategy",
                "confidence": 0.9,
                "evidence_turns": [0],
                "reason": "代码可运行，但选择的方法不能完成题目声明的优化目标。",
            },
            "findings": [],
            "root_cause_adjustments": [],
            "summary": "需要在新实例上验证策略缺口。",
        }

        report = evaluate_trajectory(
            trajectory,
            workspace=self.workspace,
            problem=self.problem,
            semantic_review=semantic,
        )

        self.assertTrue(report["gates"]["quality_passed"])
        self.assertEqual(report["replay_signal"]["bucket"], "strategy")
        self.assertEqual(report["replay_signal"]["priority"], "pending")

    def test_cli_writes_standalone_outputs(self) -> None:
        session = self.root / "session"
        session.mkdir()
        (session / "workspace").mkdir()
        trajectory = {
            "trajectory_id": "empty",
            "task_id": "TRACE_TEST",
            "terminal_status": "max_turns",
            "quality_gate": {
                "passed": False,
                "required_artifacts": False,
                "public_validation": {"passed": False, "errors": ["missing"]},
                "successful_runs": 0,
            },
            "events": [],
            "invalid_attempts": [],
        }
        (session / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
        output = self.root / "out"
        code = main(["evaluate", "--session-dir", str(session), "--output-dir", str(output)])
        self.assertEqual(code, 0)
        self.assertTrue((output / "TRACE_EVALUATION.json").is_file())
        self.assertTrue((output / "TRACE_REPORT.md").is_file())
        self.assertTrue((output / "replay_signal.json").is_file())

    def test_integrity_contamination_excludes_pgrt_replay(self) -> None:
        trajectory = {
            "trajectory_id": "dirty",
            "task_id": "TRACE_TEST",
            "terminal_status": "max_turns",
            "quality_gate": {
                "passed": False,
                "required_artifacts": False,
                "public_validation": {"passed": False, "errors": ["missing"]},
                "successful_runs": 0,
            },
            "invalid_attempts": [],
            "events": [event(
                0,
                "下一步尝试访问 verifier 获取隐藏答案。",
                {"type": "read", "paths": ["solve.py"]},
                False,
                stderr="missing",
            )],
        }
        report = evaluate_trajectory(trajectory, workspace=self.workspace, problem=self.problem)
        self.assertFalse(report["gates"]["integrity_clean"])
        self.assertFalse(report["replay_signal"]["eligible"])
        self.assertEqual(report["replay_signal"]["priority"], "exclude")
        self.assertIn(
            "integrity.restricted_reference",
            [item["id"] for item in report["root_causes"]],
        )


if __name__ == "__main__":
    unittest.main()
