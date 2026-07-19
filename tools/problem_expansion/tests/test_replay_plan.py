from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.problem_expansion.replay_plan import write_replay_plan


class ReplayPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="replay_plan_test_")
        self.root = Path(self.temp.name)
        problems = []
        for index in range(20):
            problems.append({
                "problem_id": f"TASK_{index:04d}",
                "direction": "graph_network" if index % 2 else "statistics_probability",
                "family": "shortest_path" if index % 2 else "hypothesis_test",
                "schema": "wide_table" if index % 3 else "long_table",
            })
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(
            json.dumps({"seed": 41, "problems": problems}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def distribution(self, source_digest: str = "probe-digest") -> Path:
        path = self.root / "distribution.json"
        path.write_text(json.dumps({
            "mode": "pgrt",
            "probe_context": {"source_manifest_sha256": source_digest},
            "skill_frequencies": {"debugging": 0.2, "strategy": 0.1},
            "priorities": {"debugging": "high", "strategy": "medium"},
            "errors": {
                "debugging": ["运行失败后没有根据 stderr 修复并复跑。"],
                "strategy": ["选择的局部方法无法满足全局约束。"],
            },
        }), encoding="utf-8")
        return path

    def test_plan_uses_fresh_unique_tasks_and_observed_debugging(self) -> None:
        plan = write_replay_plan(
            self.root,
            self.distribution(),
            count=9,
        )

        self.assertEqual(plan["allocation"], {"debugging": 6, "strategy": 3})
        self.assertEqual(len({item["task_id"] for item in plan["plans"]}), 9)
        debugging = [
            item for item in plan["plans"] if item["signal"]["skill"] == "debugging"
        ]
        self.assertTrue(all(
            item["trajectory_policy"]["requires_observed_failure"] for item in debugging
        ))
        self.assertTrue(all(
            not item["trajectory_policy"]["allow_synthetic_failure"]
            for item in plan["plans"]
        ))

    def test_same_probe_bank_is_rejected(self) -> None:
        digest = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "different problem-bank instance"):
            write_replay_plan(self.root, self.distribution(digest), count=4)

    def test_non_pgrt_distribution_is_rejected(self) -> None:
        path = self.distribution()
        value = json.loads(path.read_text(encoding="utf-8"))
        value["mode"] = "standalone"
        path.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "PGRT mode"):
            write_replay_plan(self.root, path, count=4)


if __name__ == "__main__":
    unittest.main()
