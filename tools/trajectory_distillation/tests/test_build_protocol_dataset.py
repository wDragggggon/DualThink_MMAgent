import unittest

from tools.trajectory_distillation.build_protocol_dataset import (
    find_internal_terms,
    needs_chinese_report,
    normalize_chinese_report_headings,
    rebuild_trajectory_inputs,
    report_headings_are_chinese,
    replace_problem_prompt,
    sanitize_model_text,
    trainable_event,
)


class InternalTermAuditTest(unittest.TestCase):
    def test_allows_normal_ml_training_sample_language(self):
        texts = (
            "训练样本数：140；预测样本数：40。",
            "基于训练样本中的显式主题关键词生成预测。",
            "使用 140 条训练样本拟合回归模型。",
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(find_internal_terms(text), [])

    def test_rejects_internal_pipeline_language(self):
        texts = (
            "这条训练样本将进入 SFT-1。",
            "由 GPT-5.4 执行轨迹精炼。",
            "学生模型不得访问 verifier。",
            "quality_gate 已通过。",
            "Harness 已完成检查。",
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertTrue(find_internal_terms(text))

    def test_sanitizes_external_evaluation_speculation(self):
        text = "若隐藏评测集或评测方采用不同评测口径，应以评测器为准。"
        sanitized = sanitize_model_text(text)
        self.assertEqual(find_internal_terms(sanitized), [])
        self.assertNotIn("评测", sanitized)
        self.assertIn("实际输入", sanitized)
        self.assertIn("下游使用方", sanitized)

    def test_sanitizes_internal_rollout_workspace_path(self):
        texts = (
            (
                'File "/repo/runs/gpt54_protocol_rebuild_v2/fresh_rollout/'
                'sessions/TASK_1/attempt_001/harness/workspace/work/solve.py"'
            ),
            (
                'File "/repo/runs/gpt54_protocol_rebuild_v2/refined_sessions/'
                'TASK_1/workspace/solve.py"'
            ),
        )
        for text in texts:
            with self.subTest(text=text):
                sanitized = sanitize_model_text(text)
                self.assertEqual(sanitized, 'File "./solve.py"')
                self.assertEqual(find_internal_terms(sanitized), [])

    def test_replaces_legacy_problem_prompt_and_keeps_dynamic_state(self):
        problem = {
            "problem": "处理公开数据。",
            "goal": "计算每条记录的结果。",
            "input_files": [{"path": "test/data/input.csv", "description": "输入记录。"}],
            "data_dictionary": {"id": "记录主键。", "value": "待计算数值。"},
            "constraints": ["结果不得重复。"],
            "required_outputs": [{"path": "submission/result.csv", "fields": ["id", "result"]}],
        }
        legacy = (
            "旧题面\n\n# 当前进度\n[步骤 1] run python solve.py：成功。\n\n"
            "# 已读取的相关文件\n\n## test/test.json\n```\n{\"old\": true}\n```\n\n"
            "请根据以上当前状态，只输出一个符合协议的下一动作 JSON。"
        )
        replaced = replace_problem_prompt(sanitize_model_text(legacy), problem)
        self.assertIn("## 字段说明", replaced)
        self.assertIn("id：记录主键。", replaced)
        self.assertIn("# 当前进度", replaced)
        self.assertNotIn("旧题面", replaced)
        self.assertNotIn("test/test.json", replaced)
        self.assertNotIn("{\"old\": true}", replaced)
        self.assertNotIn("请根据以上当前状态", replaced)

    def test_excludes_complex_inline_run_actions(self):
        simple = {"output": {"action": {"type": "run", "cmd": "python solve.py"}}}
        multiline = {"output": {"action": {"type": "run", "cmd": "python - <<'PY'\nprint(1)\nPY"}}}
        long = {"output": {"action": {"type": "run", "cmd": "python -c " + "x" * 400}}}
        oversized_input = {
            "input": "x" * 8001,
            "output": {"action": {"type": "read", "paths": ["test/data/input.csv"]}},
        }
        internal_problem_read = {
            "input": "题面已在当前输入中。",
            "output": {"action": {"type": "read", "paths": ["test/test.json"]}},
        }
        repeated_data_read = {
            "input": "# 当前进度\n[步骤 1] read test/data/input.csv：成功。",
            "output": {"action": {"type": "read", "paths": ["test/data/input.csv"]}},
        }
        placeholder_run = {
            "input": "尚未生成结果。",
            "output": {"action": {"type": "run", "cmd": "touch submission/results.csv"}},
            "environment_result": {"ok": True},
        }
        failed_run = {
            "input": "脚本已存在。",
            "output": {"action": {"type": "run", "cmd": "python solve.py"}},
            "environment_result": {"ok": False},
        }
        simple["environment_result"] = {"ok": True}
        multiline["environment_result"] = {"ok": True}
        long["environment_result"] = {"ok": True}
        oversized_input["environment_result"] = {"ok": True}
        internal_problem_read["environment_result"] = {"ok": True}
        repeated_data_read["environment_result"] = {"ok": True}
        self.assertTrue(trainable_event(simple))
        self.assertFalse(trainable_event(multiline))
        self.assertFalse(trainable_event(long))
        self.assertFalse(trainable_event(oversized_input))
        self.assertFalse(trainable_event(internal_problem_read))
        self.assertFalse(trainable_event(repeated_data_read))
        self.assertFalse(trainable_event(placeholder_run))
        self.assertFalse(trainable_event(failed_run))

    def test_requires_chinese_final_report(self):
        self.assertTrue(needs_chinese_report("# Report\nThe program completed successfully."))
        self.assertFalse(needs_chinese_report(
            "# 结果报告\n程序已成功运行，并生成规定的结果文件。所有主键均唯一，数值结果均为有限值。"
        ))

    def test_normalizes_english_report_headings(self):
        original = "# Forecast Report\n\n## Method\n中文正文。\n\n### G1\n结果。\n"
        normalized = normalize_chinese_report_headings(original)
        self.assertIn("# 计算报告", normalized)
        self.assertIn("## 方法", normalized)
        self.assertIn("### 分组 G1", normalized)
        self.assertTrue(report_headings_are_chinese(normalized))

    def test_rebuild_keeps_raw_reasons_and_only_latest_observation(self):
        problem = {
            "problem": "处理公开数据。",
            "goal": "生成结果。",
            "constraints": ["结果必须有限。"],
            "required_outputs": [
                {"path": "submission/result.csv", "description": "结果文件。"},
            ],
        }
        trajectory = {"events": [
            {
                "turn_id": 0,
                "output": {
                    "reason": "先写出主程序。",
                    "action": {
                        "type": "write", "path": "solve.py", "content": "print(1 / 0)\n",
                        "description": "主程序",
                    },
                    "state_delta": "不应保留",
                },
                "environment_result": {"action": "write", "ok": True, "results": {"stdout": "created file: solve.py"}},
                "files_changed": ["solve.py"],
            },
            {
                "turn_id": 1,
                "output": {"reason": "运行程序取得真实结果。", "action": {"type": "run", "cmd": "python solve.py"}},
                "environment_result": {"action": "run", "ok": False, "results": {"cmd": "python solve.py", "exit_code": 1, "stderr": "first-error-only"}},
                "files_changed": [],
            },
            {
                "turn_id": 2,
                "output": {"reason": "错误指向源码，先读取当前文件。", "action": {"type": "read", "paths": ["solve.py"]}},
                "environment_result": {"action": "read", "ok": True, "results": {"stdout": "===== solve.py =====\nprint(1 / 0)"}},
                "files_changed": [],
            },
            {
                "turn_id": 3,
                "output": {
                    "reason": "根据源码覆盖修正。",
                    "action": {"type": "write", "path": "solve.py", "content": "print(1)\n", "description": "主程序"},
                },
                "environment_result": {"action": "write", "ok": True, "results": {"stdout": "updated file: solve.py"}},
                "files_changed": ["solve.py"],
            },
        ]}

        rebuild_trajectory_inputs(trajectory, problem)

        self.assertNotIn("# Summary", trajectory["events"][0]["input"])
        self.assertNotIn("state_delta", trajectory["events"][0]["output"])
        self.assertIn("先写出主程序。", trajectory["events"][1]["input"])
        self.assertIn("first-error-only", trajectory["events"][2]["input"])
        self.assertIn("先写出主程序。", trajectory["events"][3]["input"])
        self.assertIn("运行程序取得真实结果。", trajectory["events"][3]["input"])
        self.assertIn("错误指向源码，先读取当前文件。", trajectory["events"][3]["input"])
        self.assertIn("===== solve.py =====", trajectory["events"][3]["input"])
        self.assertNotIn("first-error-only", trajectory["events"][3]["input"])


if __name__ == "__main__":
    unittest.main()
