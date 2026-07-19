from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.visual_agent.app import SessionRecord, VisualAgentManager


class VisualAgentManagerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.prompt = self.root / "prompt.md"
        self.prompt.write_text("system", encoding="utf-8")
        self.input_csv = self.root / "cases.csv"
        self.input_csv.write_text("case_id,value\nC1,2\n", encoding="utf-8")
        self.manager = VisualAgentManager(
            run_root=self.root / "run",
            base_url="http://127.0.0.1:1/v1",
            model="test-model",
            api_key="EMPTY",
            system_prompt=self.prompt,
            sandbox_backend="bubblewrap",
            timeout=30,
            max_concurrent_sessions=1,
            allowed_input_root=self.root,
        )

    def tearDown(self) -> None:
        self.manager.executor.shutdown(wait=False, cancel_futures=True)
        self.temp.cleanup()

    def test_build_task_copies_inputs_and_infers_fields(self) -> None:
        task_dir, problem = self.manager._build_task(
            "20260717_120000_deadbeef",
            {
                "title": "线性计算",
                "problem": "读取数据并计算结果。",
                "goal": "为每个案例输出两倍数值。",
                "constraints": ["结果必须有限。"],
                "input_paths": [str(self.input_csv)],
                "result_fields": ["case_id", "result"],
            },
        )
        self.assertTrue((task_dir / "test/data/cases.csv").is_file())
        self.assertEqual(problem["data_dictionary"]["case_id"], "输入文件中的 `case_id` 字段。")
        self.assertEqual(problem["required_outputs"][0]["fields"], ["case_id", "result"])
        persisted = json.loads((task_dir / "test/test.json").read_text(encoding="utf-8"))
        self.assertNotIn("benchmark", json.dumps(persisted, ensure_ascii=False).lower())

    def test_build_task_rejects_paths_outside_allowed_root(self) -> None:
        outside = Path(tempfile.gettempdir()) / "visual-agent-outside.csv"
        outside.write_text("x\n1\n", encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "超出允许目录"):
                self.manager._build_task(
                    "20260717_120000_deadbeef",
                    {"problem": "计算。", "goal": "输出结果。", "input_paths": [str(outside)]},
                )
        finally:
            outside.unlink(missing_ok=True)

    def test_session_record_persists_state(self) -> None:
        record = SessionRecord("20260717_120000_deadbeef", self.root / "session")
        record.update(status="running", turn_id=2)
        persisted = json.loads(record.state_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["turn_id"], 2)
        self.assertEqual(persisted["status"], "running")


if __name__ == "__main__":
    unittest.main()
