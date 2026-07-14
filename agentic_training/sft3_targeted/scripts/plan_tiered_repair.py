#!/usr/bin/env python3
"""Split remaining SFT3 repairs into transport retries and hard semantic repairs."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
LUNA_LIST = REPORTS / "repair_luna_tasks.txt"
TERRA_LIST = REPORTS / "repair_terra_tasks.txt"
PLAN_JSON = REPORTS / "TIERED_REPAIR_PLAN.json"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_list(path: Path, values: list[str]) -> None:
    path.write_text("".join(f"{value}\n" for value in values), encoding="utf-8")


def main() -> int:
    manifest = load(DATA / "MANIFEST.json")
    family = {row["task_id"]: row["family"] for row in manifest["tasks"]}
    corrected = {
        path.stem: load(path)
        for path in (DATA / "corrected_trajectories").glob("SFT3_*.json")
    }
    accepted = {
        task_id
        for task_id, row in corrected.items()
        if row.get("quality_gate", {}).get("passed")
    }
    remaining = sorted(set(family) - accepted)
    luna = [task_id for task_id in remaining if task_id not in corrected]
    terra = [task_id for task_id in remaining if task_id in corrected]

    REPORTS.mkdir(parents=True, exist_ok=True)
    write_list(LUNA_LIST, luna)
    write_list(TERRA_LIST, terra)
    result = {
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "accepted": len(accepted),
        "remaining": len(remaining),
        "luna_transport_retry": len(luna),
        "terra_hard_retry": len(terra),
        "luna_families": dict(Counter(family[item] for item in luna)),
        "terra_families": dict(Counter(family[item] for item in terra)),
        "luna_task_list": str(LUNA_LIST.relative_to(ROOT)),
        "terra_task_list": str(TERRA_LIST.relative_to(ROOT)),
    }
    PLAN_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
