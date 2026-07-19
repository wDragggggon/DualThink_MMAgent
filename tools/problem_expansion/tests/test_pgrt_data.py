from __future__ import annotations

import unittest

from tools.problem_expansion.pgrt_data import select_short_events


def event(turn: int, action_type: str, ok: bool) -> dict:
    action = {"type": action_type}
    if action_type == "run":
        action["cmd"] = "python solve.py"
    elif action_type == "write":
        action.update({"path": "solve.py", "content": "print('ok')", "description": "主程序"})
    elif action_type == "finish":
        action.update({"path": "submission/report.md", "content": "# 报告"})
    return {
        "turn_id": turn,
        "input": "公开任务与最近环境反馈",
        "output": {"reason": "根据真实反馈推进。", "action": action},
        "environment_result": {"action": action_type, "ok": ok, "results": {}},
    }


class PgrtDataTests(unittest.TestCase):
    def trajectory(self, events: list[dict]) -> dict:
        return {"quality_gate": {"passed": True}, "events": events}

    def test_debugging_requires_real_failure_repair_rerun(self) -> None:
        trajectory = self.trajectory([
            event(0, "run", False),
            event(1, "write", True),
            event(2, "run", True),
            event(3, "finish", True),
        ])
        selected = select_short_events(trajectory, "debugging")
        self.assertEqual([item["turn_id"] for item in selected], [1, 2])

    def test_debugging_rejects_synthetic_success_only_trace(self) -> None:
        trajectory = self.trajectory([event(0, "write", True), event(1, "run", True)])
        with self.assertRaisesRegex(ValueError, "real failure"):
            select_short_events(trajectory, "debugging")

    def test_completion_uses_run_and_finish(self) -> None:
        trajectory = self.trajectory([
            event(0, "write", True),
            event(1, "run", True),
            event(2, "finish", True),
        ])
        selected = select_short_events(trajectory, "completion")
        self.assertEqual([item["turn_id"] for item in selected], [1, 2])


if __name__ == "__main__":
    unittest.main()
