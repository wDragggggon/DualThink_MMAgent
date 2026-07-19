from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.visual_agent.deploy_model import adapter_base, adapter_rank, discover_checkpoints, discover_models


class DeployModelTest(unittest.TestCase):
    def test_discovers_models_and_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "models" / "org" / "base"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}", encoding="utf-8")
            (model / "tokenizer_config.json").write_text("{}", encoding="utf-8")

            checkpoint = root / "artifacts" / "run" / "checkpoint-10"
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
            (checkpoint / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": str(model), "r": 16}),
                encoding="utf-8",
            )

            self.assertEqual(discover_models(root / "models"), [model.resolve()])
            self.assertEqual(discover_checkpoints(root / "artifacts"), [checkpoint.resolve()])
            self.assertEqual(adapter_base(checkpoint), model.resolve())
            self.assertEqual(adapter_rank(checkpoint), 16)


if __name__ == "__main__":
    unittest.main()
