from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agentic_training.evaluation.cli import main
from agentic_training.evaluation.pgrt import (
    calibrate_pgrt_priorities,
    pgrt_distribution,
    validate_pgrt_signal,
)


class PgrtTraceTests(unittest.TestCase):
    def test_signal_schema_has_exactly_three_fields(self) -> None:
        signal = {"skill": "strategy", "error": "局部贪心遗漏全局容量约束。", "priority": "high"}
        validate_pgrt_signal(signal)
        with self.assertRaisesRegex(ValueError, "schema validation failed"):
            validate_pgrt_signal({**signal, "confidence": 0.9})

    def test_priority_comes_from_fold_frequency(self) -> None:
        signals = []
        for index in range(20):
            if index < 4:
                signals.append({"skill": "strategy", "error": "错误 A", "priority": "pending"})
            elif index == 4:
                signals.append({"skill": "protocol", "error": "错误 B", "priority": "pending"})
            else:
                signals.append({"skill": "none", "error": "未发现可训练错误。", "priority": "low"})
        calibration = calibrate_pgrt_priorities(signals)
        self.assertEqual(calibration["skill_frequencies"]["strategy"], 0.2)
        self.assertEqual(calibration["skill_frequencies"]["protocol"], 0.05)
        self.assertEqual(signals[0]["priority"], "high")
        self.assertEqual(signals[4]["priority"], "medium")
        self.assertEqual(signals[5]["priority"], "low")

    def test_distribution_retains_only_unique_observed_errors(self) -> None:
        records = [
            {"signal": {"skill": "strategy", "error": "遗漏容量约束。", "priority": "high"}},
            {"signal": {"skill": "strategy", "error": "遗漏容量约束。", "priority": "high"}},
        ]
        calibration = calibrate_pgrt_priorities([item["signal"] for item in records])
        value = pgrt_distribution(records, calibration)
        self.assertEqual(value["mode"], "pgrt")
        self.assertEqual(value["errors"]["strategy"], ["遗漏容量约束。"])

    def test_pgrt_batch_writes_calibrated_three_field_signals(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pgrt_trace_") as temp:
            root = Path(temp)
            sessions = root / "sessions"
            for index in range(20):
                session = sessions / f"task_{index:02d}"
                session.mkdir(parents=True)
                trajectory = {
                    "trajectory_id": f"trajectory_{index}",
                    "task_id": f"TASK_{index:02d}",
                    "terminal_status": "completed",
                    "quality_gate": {
                        "passed": True,
                        "required_artifacts": True,
                        "public_validation": {"passed": True, "errors": []},
                        "successful_runs": 1,
                    },
                    "invalid_attempts": [],
                    "events": [],
                }
                (session / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")

            def diagnosis(trajectory, objective_report, **kwargs):
                index = int(str(trajectory["task_id"]).split("_")[-1])
                if index < 4:
                    return {"skill": "strategy", "error": "遗漏容量约束。", "priority": "pending"}
                if index == 4:
                    return {"skill": "protocol", "error": "动作参数不合法。", "priority": "pending"}
                return {"skill": "none", "error": "未发现可训练错误。", "priority": "low"}

            output = root / "trace"
            with patch("agentic_training.evaluation.cli.run_pgrt_teacher_diagnosis", side_effect=diagnosis):
                code = main([
                    "pgrt-batch",
                    "--root", str(sessions),
                    "--output-dir", str(output),
                    "--teacher-base-url", "http://teacher.invalid/v1",
                    "--teacher-model", "teacher",
                    "--teacher-concurrency", "4",
                ])
            self.assertEqual(code, 0)
            signal = json.loads(
                (output / "task_00" / "PGRT_SIGNAL.json").read_text(encoding="utf-8")
            )
            self.assertEqual(set(signal), {"skill", "error", "priority"})
            self.assertEqual(signal["priority"], "high")
            distribution = json.loads(
                (output / "PGRT_SKILL_DISTRIBUTION.json").read_text(encoding="utf-8")
            )
            self.assertEqual(distribution["priorities"]["protocol"], "medium")
            repair = json.loads(
                (output / "PGRT_REPAIR_MANIFEST.json").read_text(encoding="utf-8")
            )
            self.assertEqual(repair["mode"], "pgrt_repair_check")
            self.assertEqual(repair["task_count"], 5)
            self.assertEqual(
                set(repair["tasks"][0]),
                {"task_id", "trajectory", "skill", "error", "priority"},
            )


if __name__ == "__main__":
    unittest.main()
