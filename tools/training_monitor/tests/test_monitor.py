import json
import tempfile
import unittest
from pathlib import Path

from tools.training_monitor.monitor import MonitorData, parse_log, parse_trainer_state


class TrainingMonitorTest(unittest.TestCase):
    def test_parse_trainer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer_state.json"
            path.write_text(
                json.dumps(
                    {
                        "global_step": 20,
                        "max_steps": 100,
                        "log_history": [
                            {"step": 10, "loss": 1.2, "grad_norm": 0.7, "learning_rate": 1e-4},
                            {"step": 20, "eval_loss": 1.1},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            records, metadata = parse_trainer_state(path)
            self.assertEqual([record["step"] for record in records], [10, 20])
            self.assertEqual(metadata["global_step"], 20)
            self.assertEqual(metadata["max_steps"], 100)

    def test_parse_swift_log_dictionary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            path.write_text(
                "[INFO] {'loss': 0.9, 'grad_norm': 1.3, 'learning_rate': 2e-05, 'epoch': 0.5, 'step': 4}\n",
                encoding="utf-8",
            )
            records = parse_log(path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["step"], 4)
            self.assertEqual(records[0]["loss"], 0.9)

    def test_parse_swift_step_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            path.write_text(
                "[INFO] {'loss': 0.7, 'global_step/max_steps': '12/468', 'token_acc': 0.91}\n",
                encoding="utf-8",
            )
            records = parse_log(path)
            self.assertEqual(records[0]["step"], 12)
            self.assertEqual(records[0]["max_steps"], 468)
            self.assertEqual(records[0]["token_accuracy"], 0.91)

    def test_parse_swift_eval_token_accuracy_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            path.write_text(
                "[INFO] {'eval_loss': 0.7, 'eval_token_acc': 0.84, 'global_step/max_steps': '50/250'}\n",
                encoding="utf-8",
            )
            records = parse_log(path)
            self.assertEqual(records[0]["step"], 50)
            self.assertEqual(records[0]["eval_token_accuracy"], 0.84)

    def test_snapshot_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "trainer_state.json").write_text(
                json.dumps({"global_step": 25, "max_steps": 100, "log_history": [{"step": 25, "loss": 0.8}]}),
                encoding="utf-8",
            )
            snapshot = MonitorData(root, [], 0).snapshot(force=True)
            self.assertEqual(snapshot["progress"], 25.0)
            self.assertEqual(snapshot["latest"]["loss"], 0.8)


if __name__ == "__main__":
    unittest.main()
