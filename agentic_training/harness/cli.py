"""Standard command line interface for the Agent Runtime."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .batch import run_probe_fold
from .client import OpenAICompatibleClient
from .config import RuntimeConfig, SandboxConfig
from .errors import HarnessError, RecoveryError
from .rollout import run_model_session
from .runtime import AgentSession
from .sandbox import CommandSandbox
from .schemas import REGISTRY


def _read_json(path: str) -> dict[str, Any]:
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("input must be a JSON object")
    return value


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _runtime_config(args: argparse.Namespace) -> RuntimeConfig:
    backend = getattr(args, "sandbox", "bubblewrap")
    if backend == "process" and not getattr(args, "allow_unsafe_process", False):
        raise ValueError("process backend requires --allow-unsafe-process")
    sandbox = SandboxConfig(
        backend=backend,
        timeout_sec=getattr(args, "timeout", 120),
        cpu_time_sec=getattr(args, "timeout", 120),
        docker_image=getattr(args, "docker_image", "dualthink-agent-runtime:py310"),
        docker_cpus=getattr(args, "docker_cpus", 2.0),
        docker_tmpfs_mb=getattr(args, "docker_tmpfs_mb", 256),
    )
    return RuntimeConfig(
        max_turns=getattr(args, "max_turns", 20),
        no_progress_limit=getattr(args, "no_progress_limit", 5),
        sandbox=sandbox,
    )


def cmd_init(args: argparse.Namespace) -> int:
    session = AgentSession.create(
        args.task_dir, args.session_dir,
        config=_runtime_config(args), overwrite=args.overwrite,
    )
    _print(session.state)
    return 0


def cmd_input(args: argparse.Namespace) -> int:
    print(AgentSession.open(args.session_dir).current_input())
    return 0


def cmd_step(args: argparse.Namespace) -> int:
    session = AgentSession.open(args.session_dir)
    event = session.step(_read_json(args.output))
    _print({
        "environment_result": event["environment_result"],
        "terminal_status": session.state["terminal_status"],
        "current_state": session.state["summary"],
    })
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    session = AgentSession.open(args.session_dir)
    _print({"state": session.state, "trajectory": session.trajectory()})
    return 0


def cmd_recover(args: argparse.Namespace) -> int:
    session = AgentSession.recover(
        args.session_dir,
        discard_pending=args.discard_pending,
    )
    _print({
        "recovered": True,
        "terminal_status": session.state["terminal_status"],
        "turn_id": session.state["turn_id"],
        "current_state": session.state["summary"],
    })
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    REGISTRY.validate(args.kind, _read_json(args.file))
    _print({"kind": args.kind, "valid": True})
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    config = _runtime_config(args).sandbox
    result = CommandSandbox(args.workspace.resolve(), config).probe()
    _print({
        "schemas": {name: "ok" for name in REGISTRY.schemas},
        "sandbox": config.backend,
        "sandbox_ok": result.exit_code == 0,
        "stdout": result.stdout,
        "stderr": result.stderr,
    })
    return 0 if result.exit_code == 0 else 2


def cmd_rollout(args: argparse.Namespace) -> int:
    client = OpenAICompatibleClient(args.base_url, args.model, args.api_key)
    system_prompt = args.system_prompt.read_text(encoding="utf-8")
    trajectory = run_model_session(
        task_dir=args.task_dir,
        session_dir=args.session_dir,
        client=client,
        system_prompt=system_prompt,
        config=_runtime_config(args),
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        overwrite=args.overwrite,
    )
    _print(trajectory)
    return 0 if trajectory["quality_gate"]["passed"] else 1


def cmd_batch_rollout(args: argparse.Namespace) -> int:
    manifest = run_probe_fold(
        problem_root=args.problem_root,
        fold_manifest_path=args.fold_manifest,
        fold_id=args.fold_id,
        session_root=args.session_root,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        system_prompt=args.system_prompt.read_text(encoding="utf-8"),
        runtime_config=_runtime_config(args),
        checkpoint_ref=args.checkpoint_ref,
        concurrency=args.concurrency,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        overwrite=args.overwrite,
    )
    _print(manifest)
    return 1 if manifest["infrastructure_failure_count"] else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-harness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_runtime_flags(target: argparse.ArgumentParser) -> None:
        target.add_argument(
            "--sandbox", choices=("bubblewrap", "docker", "process"), default="bubblewrap"
        )
        target.add_argument("--allow-unsafe-process", action="store_true")
        target.add_argument("--timeout", type=int, default=120)
        target.add_argument("--max-turns", type=int, default=20)
        target.add_argument("--no-progress-limit", type=int, default=5)
        target.add_argument(
            "--docker-image",
            default="dualthink-agent-runtime:py310",
            help="prebuilt image used when --sandbox docker",
        )
        target.add_argument("--docker-cpus", type=float, default=2.0)
        target.add_argument("--docker-tmpfs-mb", type=int, default=256)

    init = sub.add_parser("init", help="create or reset a task session")
    init.add_argument("--task-dir", type=Path, required=True)
    init.add_argument("--session-dir", type=Path, required=True)
    init.add_argument("--overwrite", action="store_true")
    add_runtime_flags(init)
    init.set_defaults(func=cmd_init)

    current_input = sub.add_parser("input", help="show the next model input")
    current_input.add_argument("--session-dir", type=Path, required=True)
    current_input.set_defaults(func=cmd_input)

    step = sub.add_parser("step", help="validate and execute one model output")
    step.add_argument("--session-dir", type=Path, required=True)
    step.add_argument("--output", required=True, help="JSON file or - for stdin")
    step.set_defaults(func=cmd_step)

    show = sub.add_parser("show", help="show persisted state and trajectory")
    show.add_argument("--session-dir", type=Path, required=True)
    show.set_defaults(func=cmd_show)

    recover = sub.add_parser("recover", help="rollback an interrupted action and rebuild state")
    recover.add_argument("--session-dir", type=Path, required=True)
    recover.add_argument(
        "--discard-pending",
        action="store_true",
        help="acknowledge rollback of the uncommitted action",
    )
    recover.set_defaults(func=cmd_recover)

    validate = sub.add_parser("validate", help="validate a public runtime object")
    validate.add_argument("--kind", choices=("action", "observation", "summary"), required=True)
    validate.add_argument("--file", required=True, help="JSON file or - for stdin")
    validate.set_defaults(func=cmd_validate)

    doctor = sub.add_parser("doctor", help="check schemas and sandbox availability")
    doctor.add_argument("--workspace", type=Path, required=True)
    add_runtime_flags(doctor)
    doctor.set_defaults(func=cmd_doctor)

    rollout = sub.add_parser("rollout", help="run one model through a complete task")
    rollout.add_argument("--task-dir", type=Path, required=True)
    rollout.add_argument("--session-dir", type=Path, required=True)
    rollout.add_argument("--base-url", required=True)
    rollout.add_argument("--model", required=True)
    rollout.add_argument("--api-key", default="EMPTY")
    rollout.add_argument("--system-prompt", type=Path, required=True)
    rollout.add_argument("--temperature", type=float, default=0.1)
    rollout.add_argument("--top-p", type=float, default=0.9)
    rollout.add_argument("--max-tokens", type=int, default=3072)
    rollout.add_argument("--overwrite", action="store_true")
    add_runtime_flags(rollout)
    rollout.set_defaults(func=cmd_rollout)

    batch_rollout = sub.add_parser("batch-rollout", help="run one frozen adaptive-probe fold")
    batch_rollout.add_argument("--problem-root", type=Path, required=True)
    batch_rollout.add_argument("--fold-manifest", type=Path, required=True)
    batch_rollout.add_argument("--fold-id", required=True)
    batch_rollout.add_argument("--session-root", type=Path, required=True)
    batch_rollout.add_argument("--base-url", required=True)
    batch_rollout.add_argument("--model", required=True)
    batch_rollout.add_argument("--checkpoint-ref", default="")
    batch_rollout.add_argument("--api-key", default="EMPTY")
    batch_rollout.add_argument("--system-prompt", type=Path, required=True)
    batch_rollout.add_argument("--concurrency", type=int, default=4)
    batch_rollout.add_argument("--temperature", type=float, default=0.1)
    batch_rollout.add_argument("--top-p", type=float, default=0.9)
    batch_rollout.add_argument("--max-tokens", type=int, default=3072)
    batch_rollout.add_argument("--overwrite", action="store_true")
    add_runtime_flags(batch_rollout)
    batch_rollout.set_defaults(func=cmd_batch_rollout)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        return int(args.func(args))
    except (HarnessError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"agent-harness: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
