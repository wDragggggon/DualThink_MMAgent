from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from tools.problem_expansion.catalog import DIRECTIONS, family_count, validate_catalog
from tools.problem_expansion.generate_problem_bank import (
    build_records,
    build_problem,
    direction_constraints,
    evaluate_polynomial,
    generate,
    parameter_description,
    select_combinations,
    validate_public_configuration,
)


class ProblemExpansionTests(unittest.TestCase):
    def test_catalog_has_required_coverage(self) -> None:
        validate_catalog()
        validate_public_configuration()
        self.assertEqual(len(DIRECTIONS), 15)
        self.assertEqual(family_count(), 150)
        self.assertTrue(all(len(spec["families"]) == 10 for spec in DIRECTIONS.values()))

    def test_default_selection_is_balanced_and_unique(self) -> None:
        selected = select_combinations(600, 20260715)
        signatures = {
            (item["family"], item["scene"][0], item["schema"][0], item["objective"][0])
            for item in selected
        }
        self.assertEqual(len(selected), 600)
        self.assertEqual(len(signatures), 600)
        self.assertEqual(
            Counter(item["split"] for item in selected),
            {"train": 570, "valid": 30},
        )
        by_family: dict[str, list[dict]] = defaultdict(list)
        for item in selected:
            by_family[item["family"]].append(item)
        self.assertEqual(len(by_family), 150)
        for items in by_family.values():
            self.assertEqual(len({item["scene"][0] for item in items}), 4)
            self.assertEqual(len({item["schema"][0] for item in items}), 4)
            self.assertEqual(len({item["objective"][0] for item in items}), 4)
            self.assertIn("train", {item["split"] for item in items})
            self.assertLessEqual(sum(item["split"] == "valid" for item in items), 1)
        valid = [item for item in selected if item["split"] == "valid"]
        self.assertEqual(len({item["family"] for item in valid}), 30)
        self.assertEqual(len({item["direction"] for item in valid}), 15)
        self.assertEqual(len({item["schema"][0] for item in valid}), 4)
        self.assertEqual(len({item["objective"][0] for item in valid}), 4)

    def test_all_four_schema_materializers_create_readable_tasks(self) -> None:
        selected = select_combinations(600, 20260715)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            seen = set()
            for item in selected:
                schema = item["schema"][0]
                if schema in seen:
                    continue
                problem_id = f"TEST_{len(seen) + 1}"
                problem, _ = build_problem(root / problem_id, problem_id, item, 20260715)
                self.assertEqual(problem["problem_id"], problem_id)
                for declared in problem["input_files"]:
                    self.assertTrue((root / problem_id / declared["path"]).is_file())
                seen.add(schema)
            self.assertEqual(seen, {"wide_table", "relational_split", "long_table", "json_payload"})

    def test_bisection_cases_bracket_roots(self) -> None:
        import random

        _, rows, _ = build_records("mathematical_computing", "bisection_root", random.Random(7))
        for row in rows:
            left = evaluate_polynomial(row["coefficients"], row["lower"])
            right = evaluate_polynomial(row["coefficients"], row["upper"])
            self.assertLessEqual(left * right, 0.0)

    def test_constraints_name_the_declared_output_key(self) -> None:
        constraint = direction_constraints(
            "statistics_probability", ["case_id", "result"]
        )[0]
        self.assertIn("`case_id`", constraint)
        self.assertNotIn("指定结果主键", constraint)

    def test_public_parameters_have_descriptions(self) -> None:
        selected = select_combinations(600, 20260715)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, item in enumerate(selected):
                problem_id = f"TEST_{index + 1:04d}"
                problem, _ = build_problem(root / problem_id, problem_id, item, 20260715)
                config_path = root / problem_id / "test/data/config.csv"
                if not config_path.is_file():
                    continue
                import csv

                with config_path.open("r", encoding="utf-8", newline="") as stream:
                    names = [row["parameter"] for row in csv.DictReader(stream)]
                self.assertEqual(set(names), set(problem["parameter_dictionary"]))
                self.assertTrue(all(problem["parameter_dictionary"][name] for name in names))

    def test_probability_event_is_explicit(self) -> None:
        item = next(
            item for item in select_combinations(600, 20260715)
            if item["family"] == "probability_expectation"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "task"
            problem, _ = build_problem(root, "TEST_PROB", item, 20260715)
            self.assertIn("X <= alpha", problem["goal"])
            self.assertIn("event_definition", problem["parameter_dictionary"])

    def test_parameter_description_fallback_is_readable(self) -> None:
        self.assertIn("概率", parameter_description("contact_probability", 0.2))
        self.assertIn("候选", parameter_description("lag_candidates", [1, 2]))

    def test_minimum_bank_generation_passes_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bank"
            report = generate(root, 150, 20260715, overwrite=False)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["problem_count"], 150)
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["family_count"], 150)


if __name__ == "__main__":
    unittest.main()
