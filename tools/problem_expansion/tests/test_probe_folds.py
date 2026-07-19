from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tools.problem_expansion.probe_folds import (
    assign_pgrt_incidence_folds,
    assign_probe_folds,
    write_probe_fold_manifest,
)


def entries(count: int = 40) -> list[dict]:
    return [{
        "problem_id": f"P{index:03d}",
        "direction": f"direction_{index % 5}",
        "family": f"family_{index}",
        "schema": f"schema_{index % 4}",
        "objective": f"objective_{index % 4}",
    } for index in range(count)]


class ProbeFoldTests(unittest.TestCase):
    def test_pgrt_incidence_is_exact_three_of_five_design(self) -> None:
        values = []
        for direction_index in range(15):
            for family_index in range(10):
                for variant in range(3):
                    values.append({
                        "problem_id": f"D{direction_index:02d}_F{family_index:02d}_V{variant}",
                        "direction": f"direction_{direction_index:02d}",
                        "family": f"family_{direction_index:02d}_{family_index:02d}",
                        "variant_rank": variant,
                        "schema": f"schema_{variant}",
                        "objective": f"objective_{variant}",
                    })
        folds = assign_pgrt_incidence_folds(values, seed=19)
        self.assertEqual([len(fold) for fold in folds], [90] * 5)
        family_folds = {}
        for fold_index, fold in enumerate(folds):
            self.assertEqual(set(Counter(item["direction"] for item in fold).values()), {6})
            for item in fold:
                family_folds.setdefault(item["family"], set()).add(fold_index)
        self.assertEqual(len(family_folds), 150)
        self.assertTrue(all(len(indices) == 3 for indices in family_folds.values()))

    def test_assignment_is_deterministic_balanced_and_disjoint(self) -> None:
        first = assign_probe_folds(entries(), 4, 17)
        second = assign_probe_folds(entries(), 4, 17)

        self.assertEqual(first, second)
        self.assertLessEqual(max(map(len, first)) - min(map(len, first)), 1)
        assigned = [item["problem_id"] for fold in first for item in fold]
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(set(assigned), {item["problem_id"] for item in entries()})

    def test_manifest_records_source_digest_and_fold_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(json.dumps({
                "seed": 23,
                "problems": entries(),
            }), encoding="utf-8")

            manifest = write_probe_fold_manifest(root, fold_count=4)

            self.assertTrue((root / "probe_folds.json").is_file())
            self.assertEqual(manifest["task_count"], 40)
            self.assertEqual([fold["task_count"] for fold in manifest["folds"]], [10] * 4)
            self.assertEqual(len(manifest["source_manifest_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
