from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.problem_expansion.generate_problem_bank import select_combinations
from tools.problem_expansion.trajectory_scenarios import (
    BASE_SCENARIOS,
    build_trajectory_plan,
    load_trace_reports,
    write_trajectory_plan,
)


def manifest_entries(count: int = 600) -> list[dict]:
    entries = []
    for index, item in enumerate(select_combinations(count, 20260715), start=1):
        entries.append({
            "problem_id": f"TASK_{index:04d}",
            "split": item["split"],
            "direction": item["direction"],
            "family": item["family"],
            "schema": item["schema"][0],
            "combination_signature": (
                f"{item['family']}:{item['scene'][0]}:"
                f"{item['schema'][0]}:{item['objective'][0]}"
            ),
        })
    return entries


class TrajectoryScenarioTests(unittest.TestCase):
    def test_default_plan_is_deterministic_and_covers_all_focuses(self) -> None:
        entries = manifest_entries()
        first = build_trajectory_plan(entries, 20260715)
        second = build_trajectory_plan(entries, 20260715)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 600)
        self.assertEqual(
            {item["scenario"]["id"] for item in first},
            set(BASE_SCENARIOS),
        )
        self.assertTrue(all(item["scenario"]["synthetic_failure"] is False for item in first))

    def test_targeted_probe_plan_uses_only_applicable_tasks(self) -> None:
        plans = build_trajectory_plan(
            manifest_entries(),
            20260715,
            requested_scenario="analysis_probe",
            count=20,
            split="train",
        )
        self.assertEqual(len(plans), 20)
        self.assertTrue(all(item["scenario"]["id"] == "analysis_probe" for item in plans))
        self.assertTrue(all(item["split"] == "train" for item in plans))

    def test_trace_scenario_requires_an_observed_failure(self) -> None:
        entries = manifest_entries(150)
        report = {
            "task_id": entries[0]["problem_id"],
            "evaluated_at": "2026-07-18T00:00:00Z",
            "replay_signal": {
                "eligible": True,
                "bucket": "debugging",
                "priority": "high",
                "sample_type": "repair_then_rerun",
            },
        }
        plans = build_trajectory_plan(
            entries,
            20260715,
            trace_reports={entries[0]["problem_id"]: report},
            requested_scenario="trace",
        )
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["scenario"]["id"], "real_code_repair")
        self.assertEqual(plans[0]["scenario"]["source"], "trace_observed_failure")
        self.assertFalse(plans[0]["scenario"]["synthetic_failure"])
        self.assertEqual(
            set(plans[0]["trace_signal"]),
            {"eligible", "bucket", "priority", "sample_type"},
        )

    def test_trace_plan_count_prefers_higher_priority(self) -> None:
        entries = manifest_entries(2)
        reports = {}
        for entry, priority in zip(entries, ("low", "high")):
            reports[entry["problem_id"]] = {
                "task_id": entry["problem_id"],
                "evaluated_at": "2026-07-18T00:00:00Z",
                "replay_signal": {
                    "eligible": True,
                    "bucket": "debugging",
                    "priority": priority,
                    "sample_type": "repair_then_rerun",
                },
            }

        plans = build_trajectory_plan(
            entries,
            20260715,
            trace_reports=reports,
            requested_scenario="trace",
            count=1,
        )

        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["task_id"], entries[1]["problem_id"])
        self.assertEqual(plans[0]["trace_signal"]["priority"], "high")

    def test_pending_trace_signal_cannot_enter_pgrt_plan(self) -> None:
        entries = manifest_entries(1)
        report = {
            "task_id": entries[0]["problem_id"],
            "evaluated_at": "2026-07-18T00:00:00Z",
            "replay_signal": {
                "eligible": True,
                "bucket": "debugging",
                "priority": "pending",
                "sample_type": "repair_then_rerun",
            },
        }

        plans = build_trajectory_plan(
            entries,
            20260715,
            trace_reports={entries[0]["problem_id"]: report},
            requested_scenario="trace",
        )

        self.assertEqual(plans, [])

    def test_plan_files_are_private_root_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = write_trajectory_plan(root, manifest_entries(150), 20260715)
            self.assertEqual(summary["plan_count"], 150)
            self.assertTrue((root / "trajectory_plan.jsonl").is_file())
            self.assertTrue((root / "TRAJECTORY_PLAN_SUMMARY.json").is_file())
            first = json.loads(
                (root / "trajectory_plan.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertNotIn("expected_actions", first["scenario"])
            self.assertFalse(summary["public_task_files_modified"])


if __name__ == "__main__":
    unittest.main()
