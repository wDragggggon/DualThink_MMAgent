from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentic_training.harness import (
    AgentSession,
    DockerBackend,
    RecoveryError,
    RuntimeConfig,
    SandboxConfig,
    SchemaValidationError,
    SessionEnvironment,
    validate_action_output,
    validate_observation,
    validate_summary,
)
from agentic_training.harness.executor import ActionExecutor
from agentic_training.harness.sandbox import CommandSandbox


def output(action: dict, reason: str, state_delta: str = "") -> dict:
    return {"reason": reason, "action": action, "state_delta": state_delta}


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
            "title": "数值倍增",
            "background": "给定一份公开 CSV。",
            "task": "读取每一行，将 value 乘以 2。",
            "input_files": [
                {"path": "test/data/input.csv", "description": "包含 id 和 value 的输入。"}
            ],
            "data_dictionary": {"id": "记录主键。", "value": "待计算整数。"},
            "constraints": ["结果必须覆盖全部输入记录且 id 不得重复。"],
            "required_outputs": [
                {
                    "path": "submission/result.csv",
                    "fields": ["id", "value2"],
                    "description": "逐行倍增结果。",
                },
                {"path": "submission/report.md", "description": "方法和执行结果。"},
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

    @staticmethod
    def solve_script(fields: tuple[str, str] = ("id", "value2")) -> str:
        return f'''from pathlib import Path
import csv

out = Path("submission")
out.mkdir(exist_ok=True)
with open("test/data/input.csv", newline="", encoding="utf-8") as src:
    rows = list(csv.DictReader(src))
with open(out / "result.csv", "w", newline="", encoding="utf-8") as dst:
    writer = csv.DictWriter(dst, fieldnames={list(fields)!r})
    writer.writeheader()
    for row in rows:
        writer.writerow({{{fields[0]!r}: row["id"], {fields[1]!r}: int(row["value"]) * 2}})
print(f"rows={{len(rows)}}")
'''

    def test_natural_language_input_and_harness_owned_state(self) -> None:
        session = self.create_session()
        current = session.current_input()
        self.assertIsInstance(current, str)
        self.assertIn("# 任务", current)
        self.assertIn("读取每一行，将 value 乘以 2", current)
        self.assertIn("# 当前进度", current)
        self.assertNotIn('"current_summary"', current)
        self.assertEqual(session.state["summary"]["step"], 0)

    def test_environment_reset_and_step_contract(self) -> None:
        environment = SessionEnvironment(
            self.task,
            self.root / "environment_session",
            config=self.config,
        )
        initial = environment.reset()
        self.assertEqual(initial["episode_id"], "environment_session")
        self.assertEqual(initial["turn_id"], 0)
        self.assertFalse(initial["done"])
        self.assertIn("# 任务", initial["model_input"])

        transition = environment.step(output(
            {
                "type": "write",
                "path": "solve.py",
                "content": self.solve_script(),
                "description": "读取公开 CSV 并生成逐行倍增结果的主程序",
            },
            "当前尚无主程序，需要先建立可执行基线再获得环境反馈。",
            "已建立主程序，下一步执行并检查结果。",
        ))
        self.assertEqual(transition["turn_id"], 0)
        self.assertEqual(transition["environment_result"]["action"], "write")
        self.assertFalse(transition["done"])
        self.assertIn("# 当前进度", transition["next_model_input"])
        json.dumps(transition, ensure_ascii=False)

        reopened = SessionEnvironment.open(self.root / "environment_session")
        self.assertEqual(reopened.observe()["turn_id"], 1)
        environment.close()

    def test_complete_chain_and_resume(self) -> None:
        session = self.create_session()
        actions = [
            output(
                {
                    "type": "write",
                    "path": "solve.py",
                    "content": self.solve_script(),
                    "description": "读取公开 CSV 并生成逐行倍增结果的主程序",
                },
                "需要先实现一个直接、可复现的求解程序。",
                "已编写主程序，下一步执行并检查公开产物反馈。",
            ),
            output(
                {"type": "run", "cmd": "python solve.py"},
                "主程序已存在，现在获取真实执行结果。",
                "若执行和公开产物检查通过即可整理报告。",
            ),
            output(
                {
                    "type": "finish",
                    "path": "submission/report.md",
                    "content": "# 报告\n\n主程序执行成功，公开结果文件通过结构检查。\n",
                },
                "已有成功运行和公开产物检查证据，可以结束任务。",
                "已生成最终报告。",
            ),
        ]
        events = [session.step(action) for action in actions]
        self.assertIn("公开产物检查通过", events[1]["environment_result"]["results"]["stdout"])
        self.assertEqual(session.state["terminal_status"], "completed")
        self.assertTrue(session.trajectory()["quality_gate"]["passed"])
        self.assertEqual(session.state["summary"]["step"], 3)
        self.assertNotIn("status", session.state["summary"]["files"][0])

        reopened = AgentSession.open(self.root / "session")
        self.assertEqual(reopened.state["turn_id"], 3)
        self.assertEqual(reopened.state["summary"], session.state["summary"])

    def test_finish_gate_requires_execution_evidence(self) -> None:
        session = self.create_session()
        event = session.step(output(
            {"type": "finish", "path": "submission/report.md", "content": "done"},
            "错误地提前结束。",
        ))
        self.assertFalse(event["environment_result"]["ok"])
        self.assertIn("FinishPreconditionError", event["environment_result"]["results"]["stderr"])

    def test_public_artifact_feedback_rejects_wrong_schema(self) -> None:
        session = self.create_session()
        session.step(output(
            {
                "type": "write",
                "path": "solve.py",
                "content": self.solve_script(("id", "wrong_name")),
                "description": "生成候选输出的主程序",
            },
            "先写候选程序。",
        ))
        event = session.step(output(
            {"type": "run", "cmd": "python solve.py"},
            "执行程序并读取公开检查结果。",
        ))
        self.assertTrue(event["environment_result"]["ok"])
        self.assertIn("公开产物检查未通过", event["environment_result"]["results"]["stdout"])
        self.assertIn("字段应为", event["environment_result"]["results"]["stdout"])

    def test_read_then_overwrite_and_rerun(self) -> None:
        session = self.create_session()
        session.step(output(
            {
                "type": "write",
                "path": "solve.py",
                "content": "raise RuntimeError('broken')\n",
                "description": "读取输入并生成结果的主程序",
            },
            "先实现主程序。",
        ))
        failed = session.step(output(
            {"type": "run", "cmd": "python solve.py"},
            "执行主程序获取真实反馈。",
        ))
        self.assertFalse(failed["environment_result"]["ok"])
        session.step(output(
            {"type": "read", "paths": ["solve.py"]},
            "报错与主程序相关，需要读取当前源码后再修改。",
        ))
        self.assertIn("# 已读取的相关文件", session.current_input())
        session.step(output(
            {
                "type": "write",
                "path": "solve.py",
                "content": self.solve_script(),
                "description": "读取公开 CSV 并生成逐行倍增结果的主程序",
            },
            "结合报错和当前源码，覆盖写入修正版。",
            "已修复主程序，下一步立即复跑。",
        ))
        repaired = session.step(output(
            {"type": "run", "cmd": "python solve.py"},
            "修复后立即执行同一命令验证。",
        ))
        self.assertTrue(repaired["environment_result"]["ok"])
        self.assertIn("rows=2", repaired["environment_result"]["results"]["stdout"])

    def test_interrupted_action_rolls_back(self) -> None:
        session = self.create_session()
        session.step(output(
            {
                "type": "write",
                "path": "solve.py",
                "content": "print('ok')\n",
                "description": "测试恢复机制的工作脚本",
            },
            "创建测试文件。",
        ))
        session.store.prepare_workspace(session.workspace)
        session.store.append({"kind": "intent", "turn_id": 1, "output": {"simulated": True}})
        (session.workspace / "solve.py").write_text("BROKEN\n", encoding="utf-8")
        (session.workspace / "partial.txt").write_text("partial\n", encoding="utf-8")

        with self.assertRaises(RecoveryError):
            AgentSession.open(self.root / "session")
        recovered = AgentSession.recover(self.root / "session", discard_pending=True)
        self.assertEqual((recovered.workspace / "solve.py").read_text(), "print('ok')\n")
        self.assertFalse((recovered.workspace / "partial.txt").exists())
        self.assertEqual(recovered.state["turn_id"], 1)

    def test_public_inputs_are_read_only(self) -> None:
        session = self.create_session()
        observation, changed, _ = ActionExecutor(session.workspace, self.config.sandbox).execute({
            "type": "write",
            "path": "test/data/evil.py",
            "content": "print('bad')",
            "description": "不应允许写入的文件",
        })
        self.assertFalse(observation["ok"])
        self.assertEqual(changed, [])
        self.assertFalse((session.workspace / "test/data/evil.py").exists())

    def test_sandbox_violation_is_rolled_back(self) -> None:
        session = self.create_session()
        event = session.step(output(
            {"type": "run", "cmd": "ln -s /etc/passwd leaked_link"},
            "尝试执行会越出工作区的命令。",
        ))
        self.assertFalse(event["environment_result"]["ok"])
        self.assertIn("SandboxViolationError", event["environment_result"]["results"]["stderr"])
        self.assertEqual(event["files_changed"], [])
        self.assertFalse((session.workspace / "leaked_link").exists())

    def test_three_public_schemas_share_one_registry(self) -> None:
        validate_action_output(output(
            {"type": "run", "cmd": "python solve.py"},
            "执行主程序。",
        ))
        validate_observation({
            "action": "run",
            "ok": False,
            "results": {"cmd": "python solve.py", "exit_code": 1, "stderr": "error"},
        })
        validate_summary({"step": 0, "state": "尚未执行动作。", "files": []})
        with self.assertRaises(SchemaValidationError):
            validate_observation({"ok": True})

    def test_schema_allows_substantive_decision_reasoning(self) -> None:
        reasoning = (
            "最新运行虽然正常退出，但公开检查指出结果字段不符合题目契约，"
            "因此当前问题不是算法未运行，而是输出映射错误。"
            "直接结束会留下结构错误，重新分析全部数据又不会减少该不确定性。"
            "下一步应读取主程序中构造结果表的部分，确认字段命名后完整覆盖修正，"
            "再复跑原命令并以新的公开检查结果判断是否完成。"
        ) * 5
        validate_action_output(output(
            {"type": "read", "paths": ["solve.py"]},
            reasoning,
            "公开输出字段仍不符合要求，下一步定位结果表构造逻辑。",
        ))
        self.assertGreater(len(reasoning), 600)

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

    def test_docker_backend_builds_isolated_command(self) -> None:
        session = self.create_session()
        config = SandboxConfig(
            backend="docker",
            timeout_sec=10,
            cpu_time_sec=10,
            memory_mb=1024,
            workspace_size_mb=32,
            max_processes=64,
            docker_image="dualthink-agent-runtime:test",
            docker_cpus=1.5,
            docker_tmpfs_mb=64,
        )
        backend = DockerBackend(
            session.workspace,
            config,
            docker_binary="/usr/bin/docker",
        )
        argv = backend.build_command("python solve.py")
        joined = " ".join(argv)
        self.assertEqual(argv[:2], ["/usr/bin/docker", "run"])
        self.assertIn("--network none", joined)
        self.assertIn("--read-only", argv)
        self.assertIn("--cap-drop=ALL", argv)
        self.assertIn("--security-opt=no-new-privileges", argv)
        self.assertIn("--pull=never", argv)
        self.assertIn("dualthink-agent-runtime:test", argv)
        self.assertIn(f"src={session.workspace},dst=/workspace", joined)
        self.assertIn(f"src={session.workspace / 'test'},dst=/workspace/test,readonly", joined)
        self.assertEqual(argv[-5:], [
            "dualthink-agent-runtime:test",
            "/bin/bash", "--noprofile", "--norc", "-c", "python solve.py",
        ][-5:])

    def test_docker_config_round_trip(self) -> None:
        config = SandboxConfig(
            backend="docker",
            docker_image="dualthink-agent-runtime:test",
            docker_cpus=3.0,
            docker_tmpfs_mb=128,
        )
        self.assertEqual(SandboxConfig.from_dict(config.to_dict()), config)


if __name__ == "__main__":
    unittest.main()
