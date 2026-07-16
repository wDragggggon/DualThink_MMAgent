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
    evaluate_polynomial,
    generate,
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
        self.assertEqual(Counter(item["split"] for item in selected), {"train": 480, "valid": 60, "test": 60})
        by_family: dict[str, list[dict]] = defaultdict(list)
        for item in selected:
            by_family[item["family"]].append(item)
        self.assertEqual(len(by_family), 150)
        for items in by_family.values():
            self.assertEqual(len({item["scene"][0] for item in items}), 4)
            self.assertEqual(len({item["schema"][0] for item in items}), 4)
            self.assertEqual(len({item["objective"][0] for item in items}), 4)
            self.assertEqual(len({item["split"] for item in items}), 1)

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
