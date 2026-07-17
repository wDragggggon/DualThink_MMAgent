#!/usr/bin/env python3
"""Offline training dashboard for Swift and Hugging Face trainer outputs."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import subprocess
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse


STATIC_DIR = Path(__file__).resolve().parent / "static"
METRIC_NAMES = {
    "loss",
    "eval_loss",
    "grad_norm",
    "learning_rate",
    "epoch",
    "accuracy",
    "eval_accuracy",
    "token_accuracy",
    "eval_token_accuracy",
    "train_samples_per_second",
    "train_steps_per_second",
}
METRIC_ALIASES = {
    "train_loss": "loss",
    "train/loss": "loss",
    "eval/loss": "eval_loss",
    "train/grad_norm": "grad_norm",
    "train/learning_rate": "learning_rate",
    "train/epoch": "epoch",
    "acc": "token_accuracy",
    "token_acc": "token_accuracy",
    "eval_token_acc": "eval_token_accuracy",
}
LOG_RECORD_RE = re.compile(r"\{.*\}")
STEP_RE = re.compile(r"(?:global_)?step\s*[=:]\s*(\d+)", re.IGNORECASE)
STEP_PAIR_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def finite_number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(float(value)) else None


def normalize_record(record: dict[str, Any], fallback_step: int) -> dict[str, Any] | None:
    normalized: dict[str, Any] = {}
    step_pair = record.get("global_step/max_steps")
    if isinstance(step_pair, str):
        match = STEP_PAIR_RE.match(step_pair)
        if match:
            normalized["step"] = int(match.group(1))
            normalized["max_steps"] = int(match.group(2))

    for raw_key, raw_value in record.items():
        key = METRIC_ALIASES.get(str(raw_key), str(raw_key))
        value = finite_number(raw_value)
        if value is None:
            continue
        if key in METRIC_NAMES or key in {"step", "global_step", "max_steps"} or key.startswith("eval_"):
            normalized[key] = value

    step = normalized.pop("global_step", normalized.get("step", fallback_step))
    normalized["step"] = int(step)
    if len(normalized) == 1:
        return None
    return normalized


def parse_mapping(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return None
    return value if isinstance(value, dict) else None


def parse_trainer_state(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], {}

    records = []
    for index, item in enumerate(state.get("log_history", []), start=1):
        if isinstance(item, dict):
            record = normalize_record(item, index)
            if record:
                records.append(record)

    metadata = {
        "global_step": finite_number(state.get("global_step")),
        "max_steps": finite_number(state.get("max_steps")),
        "best_metric": finite_number(state.get("best_metric")),
        "best_model_checkpoint": state.get("best_model_checkpoint"),
        "epoch": finite_number(state.get("epoch")),
    }
    return records, {key: value for key, value in metadata.items() if value is not None}


def parse_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for index, line in enumerate(handle, start=1):
                value = parse_mapping(line.strip())
                if value:
                    record = normalize_record(value, index)
                    if record:
                        records.append(record)
    except OSError:
        return []
    return records


def parse_log(path: Path) -> list[dict[str, Any]]:
    records = []
    inferred_step = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                step_match = STEP_RE.search(line)
                if step_match:
                    inferred_step = int(step_match.group(1))
                match = LOG_RECORD_RE.search(line)
                if not match:
                    continue
                value = parse_mapping(match.group(0))
                if not value:
                    continue
                inferred_step += 1
                record = normalize_record(value, inferred_step)
                if record:
                    inferred_step = max(inferred_step, int(record["step"]))
                    records.append(record)
    except OSError:
        return []
    return records


def discover_sources(root: Path, explicit_logs: Iterable[Path]) -> list[Path]:
    sources: list[Path] = []
    if root.is_file():
        sources.append(root)
    elif root.exists():
        trainer_states = list(root.rglob("trainer_state.json"))
        if trainer_states:
            sources.append(max(trainer_states, key=lambda item: item.stat().st_mtime))

        for name in ("logging.jsonl", "metrics.jsonl"):
            candidates = list(root.rglob(name))
            if candidates:
                sources.append(max(candidates, key=lambda item: item.stat().st_mtime))

        log_candidates = [
            item
            for pattern in ("*train*.log", "trainer.log", "run.log")
            for item in root.rglob(pattern)
        ]
        if log_candidates:
            sources.append(max(log_candidates, key=lambda item: item.stat().st_mtime))

    sources.extend(path for path in explicit_logs if path.exists())
    return list(dict.fromkeys(path.resolve() for path in sources))


def merge_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = {}
    for record in records:
        step = int(record["step"])
        by_step.setdefault(step, {"step": step}).update(record)
    return [by_step[step] for step in sorted(by_step)]


def read_tail(path: Path | None, lines: int = 80) -> str:
    if path is None:
        return ""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return "".join(deque(handle, maxlen=lines))
    except OSError:
        return ""


def gpu_snapshot() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3, check=True)
    except (OSError, subprocess.SubprocessError):
        return []

    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 7:
            continue
        index, name, utilization, memory_used, memory_total, temperature, power = parts
        try:
            gpus.append(
                {
                    "index": int(index),
                    "name": name,
                    "utilization": float(utilization),
                    "memory_used": float(memory_used),
                    "memory_total": float(memory_total),
                    "temperature": float(temperature),
                    "power": float(power),
                }
            )
        except ValueError:
            continue
    return gpus


class MonitorData:
    def __init__(self, root: Path, explicit_logs: list[Path], cache_seconds: float) -> None:
        self.root = root
        self.explicit_logs = explicit_logs
        self.cache_seconds = cache_seconds
        self.lock = threading.Lock()
        self.cached_at = 0.0
        self.cached: dict[str, Any] = {}

    def snapshot(self, force: bool = False) -> dict[str, Any]:
        with self.lock:
            if not force and time.monotonic() - self.cached_at < self.cache_seconds:
                return self.cached

            sources = discover_sources(self.root, self.explicit_logs)
            all_records: list[dict[str, Any]] = []
            metadata: dict[str, Any] = {}
            newest_log: Path | None = None
            newest_mtime = 0.0

            for source in sources:
                if source.name == "trainer_state.json":
                    records, state_metadata = parse_trainer_state(source)
                    metadata.update(state_metadata)
                elif source.suffix == ".jsonl":
                    records = parse_jsonl(source)
                else:
                    records = parse_log(source)
                    mtime = source.stat().st_mtime
                    if mtime > newest_mtime:
                        newest_log, newest_mtime = source, mtime
                all_records.extend(records)

            records = merge_records(all_records)
            latest: dict[str, Any] = {}
            for record in records:
                latest.update(record)
            latest.update({key: value for key, value in metadata.items() if key not in latest})

            step = int(latest.get("step", metadata.get("global_step", 0)) or 0)
            max_steps = int(metadata.get("max_steps", latest.get("max_steps", 0)) or 0)
            progress = min(100.0, step * 100.0 / max_steps) if max_steps else None
            mtimes = [source.stat().st_mtime for source in sources]
            updated_at = max(mtimes) if mtimes else None
            age_seconds = max(0.0, time.time() - updated_at) if updated_at else None
            if not sources:
                state = "waiting"
            elif max_steps and step >= max_steps:
                state = "completed"
            elif age_seconds is not None and age_seconds <= 180:
                state = "active"
            else:
                state = "idle"

            self.cached = {
                "state": state,
                "root": str(self.root),
                "updated_at": updated_at,
                "age_seconds": age_seconds,
                "progress": progress,
                "step": step,
                "max_steps": max_steps,
                "latest": latest,
                "records": records,
                "sources": [str(source) for source in sources],
                "gpus": gpu_snapshot(),
                "log_tail": read_tail(newest_log),
            }
            self.cached_at = time.monotonic()
            return self.cached


class DashboardHandler(BaseHTTPRequestHandler):
    monitor: MonitorData

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}", flush=True)

    def send_bytes(self, content: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/status":
            payload = json.dumps(self.monitor.snapshot(), ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_bytes(payload, "application/json; charset=utf-8")
            return
        if path == "/health":
            self.send_bytes(b'{"ok":true}', "application/json")
            return

        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/styles.css": ("styles.css", "text/css; charset=utf-8"),
        }
        target = files.get(path)
        if not target:
            self.send_bytes(b"Not found", "text/plain", HTTPStatus.NOT_FOUND)
            return
        filename, content_type = target
        self.send_bytes((STATIC_DIR / filename).read_bytes(), content_type)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve an offline training metrics dashboard.")
    parser.add_argument("--root", type=Path, default=Path("runs"), help="Training output directory or metric file.")
    parser.add_argument("--log", action="append", type=Path, default=[], help="Additional plain log or JSONL file.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--cache-seconds", type=float, default=2.0)
    parser.add_argument("--snapshot", action="store_true", help="Print one JSON snapshot and exit.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    monitor = MonitorData(args.root.resolve(), [path.resolve() for path in args.log], args.cache_seconds)
    if args.snapshot:
        print(json.dumps(monitor.snapshot(force=True), ensure_ascii=False, indent=2, allow_nan=False))
        return

    DashboardHandler.monitor = monitor
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Training monitor: http://{args.host}:{args.port}", flush=True)
    print(f"Watching: {monitor.root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
