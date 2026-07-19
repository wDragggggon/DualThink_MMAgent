from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentic_training.pgrt.data_block import build_token_balanced_block
from agentic_training.pgrt.guard import build_guard_manifest
from agentic_training.pgrt.repair import build_repair_fold
from agentic_training.pgrt.state import initialize_cycle, load_cycle, record_stage


def sample(sample_id: str, action: str, token_count: int) -> dict:
    return {
        "sample_id": sample_id,
        "messages": [{
            "role": "assistant",
            "content": json.dumps({"action": {"type": action}, "size": token_count}),
        }],
        "test_token_count": token_count,
    }


class PgrtControlTests(unittest.TestCase):
    def test_token_block_meets_history_output_budget(self) -> None:
        targeted = [sample(f"target_{index}", "write", 100) for index in range(3)]
        history = [
            sample(f"history_{index}", "read" if index % 2 else "run", 25)
            for index in range(12)
        ]
        records, manifest = build_token_balanced_block(
            targeted,
            history,
            token_counter=lambda text: next(
                item["test_token_count"] for item in targeted + history
                if json.loads(text)["size"] == item["test_token_count"]
            ),
            replay_fraction=0.25,
            seed=7,
        )
        self.assertEqual(manifest["targeted_output_tokens"], 300)
        self.assertEqual(manifest["history_output_tokens"], 100)
        self.assertEqual(manifest["actual_history_fraction"], 0.25)
        self.assertEqual(len(records), 7)

    def test_state_blocks_formal_training_in_gray_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "cycle"
            initialize_cycle(root, {
                "formal_training_enabled": False,
                "adaptive_probe": {"fold_count": 5},
            })
            for stage in ("probe_complete", "trace_complete", "data_complete", "train_ready"):
                record_stage(root, "fold_01", stage)
            with self.assertRaises(PermissionError):
                record_stage(root, "fold_01", "trained")
            self.assertEqual(load_cycle(root)["folds"][0]["stage"], "train_ready")

    def test_state_rejects_skipped_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "cycle"
            initialize_cycle(root, {
                "formal_training_enabled": False,
                "adaptive_probe": {"fold_count": 5},
            })
            with self.assertRaisesRegex(ValueError, "invalid PGRT transition"):
                record_stage(root, "fold_01", "trace_complete")

    def test_guard_has_five_four_task_folds_and_separate_source(self) -> None:
        entries = [{
            "problem_id": f"T{index:03d}",
            "direction": f"D{index % 15}",
            "family": f"F{index}",
            "schema": f"S{index % 4}",
        } for index in range(60)]
        value = build_guard_manifest(
            {"problems": entries},
            source_sha256="guard",
            adaptive_probe_sha256="probe",
            seed=3,
        )
        self.assertEqual([item["task_count"] for item in value["folds"]], [4] * 5)
        self.assertEqual(value["tasks_per_round"], 16)
        with self.assertRaises(ValueError):
            build_guard_manifest(
                {"problems": entries},
                source_sha256="same",
                adaptive_probe_sha256="same",
            )

    def test_repair_fold_is_explicitly_forbidden_for_training(self) -> None:
        probe = {
            "source_manifest": "manifest.json",
            "source_manifest_sha256": "abc",
            "folds": [{"fold_id": "fold_01", "task_ids": ["A", "B", "C"]}],
        }
        repair = build_repair_fold(
            {"tasks": [{"task_id": "A"}, {"task_id": "B"}, {"task_id": "outside"}]},
            probe,
            fold_id="fold_01",
        )
        self.assertEqual(repair["folds"][0]["task_ids"], ["A", "B"])
        self.assertEqual(repair["training_use"], "forbidden")


if __name__ == "__main__":
    unittest.main()
