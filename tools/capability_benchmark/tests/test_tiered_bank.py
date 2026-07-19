from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tools.capability_benchmark.difficulty_catalog import (
    DIFFICULTY_BY_DIRECTION,
    family_difficulty_map,
)
from tools.capability_benchmark.generate_tiered_bank import generate
from tools.problem_expansion.generate_problem_bank import (
    FAMILY_PUBLIC_FIELD_OVERRIDES,
    all_families,
)


ROOT = Path(__file__).resolve().parents[3]


class TieredCapabilityBankTests(unittest.TestCase):
    def test_difficulty_catalog_covers_every_family_once(self):
        assigned = family_difficulty_map()
        catalog = {item["family"] for item in all_families()}
        self.assertEqual(set(assigned), catalog)
        self.assertEqual(Counter(assigned.values()), Counter({
            "easy": 50,
            "normal": 50,
            "hard": 50,
        }))
        for levels in DIFFICULTY_BY_DIRECTION.values():
            self.assertEqual(set(levels), {"easy", "normal", "hard"})

    def test_geometry_families_keep_required_coordinates(self):
        for family in (
            "convex_hull",
            "point_in_polygon",
            "polygon_area",
            "nearest_site",
            "coordinate_transform",
            "obstacle_path",
        ):
            self.assertTrue({"x", "y"} <= FAMILY_PUBLIC_FIELD_OVERRIDES[family])

    def test_full_generation_passes_independence_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "capability"
            report = generate(
                output,
                training_root=ROOT / "agentic_training" / "problems",
                seed=20260718,
                overwrite=False,
            )
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["difficulty_counts"], {
                "easy": 50,
                "hard": 50,
                "normal": 50,
            })
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["problems"]), 150)
            self.assertTrue((output / "TASK_CATALOG.md").is_file())


if __name__ == "__main__":
    unittest.main()

