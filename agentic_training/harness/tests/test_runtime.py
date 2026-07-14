from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentic_training.harness import (
    AgentSession,
    RecoveryError,
    RuntimeConfig,
    SandboxConfig,
    SchemaValidationError,
    validate_action_output,
    validate_observation,
    validate_summary,
)
from agentic_training.harness.executor import ActionExecutor
from agentic_training.harness.sandbox import CommandSandbox


def output(
    action: dict,
    state: str,
    files: list[dict] | None = None,
    *,
    first: bool = False,
) -> dict:
    memory = {"state": state, "files": files or []}
    if first:
        memory.update({
            "goal": "读取公开输入并生成结构正确的计算结果。",
            "hard_constraints": ["结果必须覆盖全部输入记录。"],
        })
    return {
        "think": {"plan": state, "config": "使用 Python 标准库；固定、可复现地执行。"},
        "action": action,
        "memory_update": memory,
    }


class RuntimeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="agent_runtime_test_")
        self.root = Path(self.temp.name)
        self.task = self.root / "task"
        data = self.task / "test/data"
        data.mkdir(parents=True)
        (data / "input.csv").write_text("id,value\na,2\nb,3\n", encoding="utf-8")
        problem = {
            "problem_id": "TEST_001",
            "task": "将 value 乘以 2。",
            "constraints": ["结果必须覆盖全部输入记录。"],
            "required_outputs": [
                {"path": "submission/result.csv", "fields": ["id", "value2"]},
                {"path": "submission/report.md"},
            ],
        }
        (self.task / "test/test.json").write_text(
            json.dumps(problem, ensure_ascii=False), encoding="utf-8"
        )
        self.config = RuntimeConfig(
            max_turns=8,
            no_progress_limit=5,
            sandbox=SandboxConfig(
                backend="process",
                timeout_sec=10,
                cpu_time_sec=10,
                memory_mb=1024,
                workspace_size_mb=32,
            ),
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def create_session(self) -> AgentSession:
        return AgentSession.create(
            self.task, self.root / "session", config=self.config, overwrite=True
        )

    def test_complete_chain_and_resume(self) -> None:
        session = self.create_session()
        solve = """from pathlib import Path
import csv
out = Path('submission')
out.mkdir(exist_ok=True)
with open('test/data/input.csv', newline='', encoding='utf-8') as src:
    rows = list(csv.DictReader(src))
with open(out / 'result.csv', 'w', newline='', encoding='utf-8') as dst:
    writer = csv.DictWriter(dst, fieldnames=['id', 'value2'])
    writer.writeheader()
    for row in rows:
        writer.writerow({'id': row['id'], 'value2': int(row['value']) * 2})
print(f'rows={len(rows)}')
"""
        checker = """import csv
with open('submission/result.csv', newline='', encoding='utf-8') as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 2
assert [row['value2'] for row in rows] == ['4', '6']
print('self-check passed')
"""
        actions = [
            output(
                {"type": "code", "path": "solve.py", "content": solve},
                "创建主解题脚本。",
                [
                    {"path": "solve.py", "description": "读取公开 CSV 并生成倍增结果的主脚本"},
                    {"path": "submission/result.csv", "description": "覆盖全部输入记录的倍增结果"},
                ],
                first=True,
            ),
            output({"type": "run", "cmd": "python solve.py"}, "运行主脚本。"),
            output(
                {"type": "code", "path": ".agent/check.py", "content": checker},
                "创建独立结果检查脚本。",
                [{"path": ".agent/check.py", "description": "检查结果覆盖率和值正确性的自检脚本"}],
            ),
            output({"type": "run", "cmd": "python .agent/check.py"}, "运行独立自检。"),
            output(
                {"type": "report", "path": "submission/report.md", "content": "# 报告\n\n主脚本和独立自检均已成功运行。\n"},
                "根据执行证据写入最终报告。",
                [{"path": "submission/report.md", "description": "记录方法和验证证据的最终报告"}],
            ),
        ]
        for action in actions:
            session.step(action)

        self.assertEqual(session.state["terminal_status"], "completed")
        self.assertTrue(session.trajectory()["quality_gate"]["passed"])
        reopened = AgentSession.open(self.root / "session")
        self.assertEqual(reopened.state["turn_id"], 5)
        self.assertEqual(reopened.state["summary"], session.state["summary"])
        self.assertEqual(len(reopened.events), 5)

    def test_report_gate_rejects_unsupported_claim(self) -> None:
        session = self.create_session()
        event = session.step(output(
            {"type": "report", "path": "submission/report.md", "content": "done"},
            "在没有运行证据时尝试报告。",
            first=True,
        ))
        self.assertFalse(event["environment_result"]["ok"])
        self.assertIn("ReportPreconditionError", event["environment_result"]["results"]["stderr"])

    def test_interrupted_action_rolls_back(self) -> None:
        session = self.create_session()
        session.step(output(
            {"type": "code", "path": "solve.py", "content": "print('ok')\n"},
            "创建一个脚本。",
            [{"path": "solve.py", "description": "测试恢复机制的脚本"}],
            first=True,
        ))
        session.store.prepare_workspace(session.workspace)
        session.store.append({"kind": "intent", "turn_id": 1, "output": {"simulated": True}})
        (session.workspace / "solve.py").write_text("BROKEN\n", encoding="utf-8")
        (session.workspace / "partial.txt").write_text("partial\n", encoding="utf-8")

        with self.assertRaises(RecoveryError):
            AgentSession.open(self.root / "session")
        with self.assertRaises(RecoveryError):
            AgentSession.recover(self.root / "session")
        recovered = AgentSession.recover(self.root / "session", discard_pending=True)
        self.assertEqual((recovered.workspace / "solve.py").read_text(encoding="utf-8"), "print('ok')\n")
        self.assertFalse((recovered.workspace / "partial.txt").exists())
        self.assertEqual(recovered.state["turn_id"], 1)

    def test_public_inputs_are_read_only(self) -> None:
        session = self.create_session()
        observation, changed, _ = ActionExecutor(session.workspace, self.config.sandbox).execute({
            "type": "code",
            "path": "test/data/evil.py",
            "content": "print('bad')",
        })
        self.assertFalse(observation["ok"])
        self.assertEqual(changed, [])
        self.assertFalse((session.workspace / "test/data/evil.py").exists())

    def test_failed_run_requires_read_then_edit(self) -> None:
        session = self.create_session()
        session.step(output(
            {"type": "code", "path": "solve.py", "content": "raise RuntimeError('broken')\n"},
            "创建待调试脚本。",
            [{"path": "solve.py", "description": "当前包含真实运行错误的主脚本"}],
            first=True,
        ))
        failed = session.step(output(
            {"type": "run", "cmd": "python solve.py"}, "运行脚本以获取真实错误。"
        ))
        self.assertFalse(failed["environment_result"]["ok"])
        read_event = session.step(output(
            {"type": "read", "paths": ["solve.py"]}, "读取失败脚本的当前源码。"
        ))
        self.assertTrue(read_event["environment_result"]["ok"])
        self.assertIsNotNone(session.current_input().get("source_context"))
        session.step(output(
            {"type": "edit", "path": "solve.py", "content": "print('fixed')\n"},
            "依据错误和源码修复脚本。",
            [{"path": "solve.py", "description": "已修复运行错误的主脚本"}],
        ))
        repaired = session.step(output(
            {"type": "run", "cmd": "python solve.py"}, "立即最小化复跑修复后的脚本。"
        ))
        self.assertTrue(repaired["environment_result"]["ok"])
        self.assertIn("fixed", repaired["environment_result"]["results"]["stdout"])

    def test_sandbox_violation_is_rolled_back(self) -> None:
        session = self.create_session()
        event = session.step(output(
            {"type": "run", "cmd": "ln -s /etc/passwd leaked_link"},
            "运行命令并检查工作区安全边界。",
            first=True,
        ))
        self.assertFalse(event["environment_result"]["ok"])
        self.assertIn("SandboxViolationError", event["environment_result"]["results"]["stderr"])
        self.assertEqual(event["files_changed"], [])
        self.assertFalse((session.workspace / "leaked_link").exists())

    def test_three_public_schemas_share_one_registry(self) -> None:
        valid_action = output(
            {"type": "run", "cmd": "python solve.py"}, "运行脚本。", first=True
        )
        validate_action_output(valid_action)
        validate_observation({
            "action": "run",
            "ok": False,
            "results": {"cmd": "python solve.py", "exit_code": 1, "stderr": "error"},
        })
        validate_summary({
            "goal": "完成任务。",
            "hard_constraints": [],
            "state": "尚未运行。",
            "files": [],
        })
        with self.assertRaises(SchemaValidationError):
            validate_observation({"ok": True})

    def test_command_timeout_kills_process_group(self) -> None:
        session = self.create_session()
        config = SandboxConfig(
            backend="process",
            timeout_sec=1,
            cpu_time_sec=10,
            memory_mb=1024,
            workspace_size_mb=32,
        )
        result = CommandSandbox(session.workspace, config).run(
            "python -c \"import time; time.sleep(5)\""
        )
        self.assertTrue(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertIn("TimeoutError", result.stderr)


if __name__ == "__main__":
    unittest.main()
