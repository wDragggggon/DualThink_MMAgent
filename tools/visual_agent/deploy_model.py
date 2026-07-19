#!/usr/bin/env python3
"""Interactively select a local base model and optional LoRA checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = Path("/home/wenlong/.cache/modelscope/hub/models")
DEFAULT_CHECKPOINT_ROOT = PROJECT_ROOT / "agentic_training" / "artifacts"
DEFAULT_SWIFT_ENV = Path("/home/wenlong/miniforge3-clean/envs/swift-vllm")
DEPLOYMENT_STATE = PROJECT_ROOT / "runs" / "visual_agent" / "deployment.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_state(value: dict[str, Any]) -> None:
    DEPLOYMENT_STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = DEPLOYMENT_STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(DEPLOYMENT_STATE)


def discover_models(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    models = {
        path.parent.resolve()
        for path in root.rglob("config.json")
        if "checkpoint-" not in path.parent.name
        and (path.parent / "tokenizer_config.json").is_file()
    }
    return sorted(models, key=lambda path: str(path).lower())


def discover_checkpoints(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    checkpoints = {
        path.parent.resolve()
        for path in root.rglob("adapter_config.json")
        if (path.parent / "adapter_model.safetensors").is_file()
    }
    return sorted(checkpoints, key=lambda path: path.stat().st_mtime, reverse=True)


def adapter_base(checkpoint: Path) -> Path | None:
    try:
        config = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw = str(config.get("base_model_name_or_path") or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path.resolve() if path.exists() else path


def adapter_rank(checkpoint: Path) -> int:
    try:
        config = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
        return max(1, int(config.get("r", 32)))
    except (OSError, ValueError, json.JSONDecodeError):
        return 32


def path_label(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def select_option(title: str, options: list[tuple[str, Path | None]], default: int = 0) -> Path | None:
    if not options:
        raise ValueError(f"没有发现可选的{title}")
    print(f"\n{title}")
    for index, (label, _) in enumerate(options, start=1):
        suffix = " [推荐]" if index - 1 == default else ""
        print(f"  {index:>2}. {label}{suffix}")
    while True:
        raw = input(f"选择 [默认 {default + 1}]：").strip()
        if not raw:
            return options[default][1]
        try:
            index = int(raw) - 1
        except ValueError:
            print("请输入列表中的数字。")
            continue
        if 0 <= index < len(options):
            return options[index][1]
        print("选择超出范围。")


def choose_paths(args: argparse.Namespace) -> tuple[Path, Path | None]:
    models = discover_models(args.model_root)
    checkpoints = discover_checkpoints(args.checkpoint_root)

    if args.list:
        print("Local models:")
        for path in models:
            print(f"  {path}")
        print("\nLoRA checkpoints:")
        for path in checkpoints:
            base = adapter_base(path)
            print(f"  {path}  (base={base or 'unknown'})")
        raise SystemExit(0)

    checkpoint: Path | None
    if args.checkpoint is not None:
        checkpoint = None if args.checkpoint.lower() in {"none", "base", "-"} else Path(args.checkpoint).expanduser().resolve()
    elif sys.stdin.isatty():
        options = [("不加载 LoRA，仅部署基础模型", None)]
        options.extend((path_label(path, args.checkpoint_root), path) for path in checkpoints)
        checkpoint = select_option("LoRA checkpoint", options, default=1 if checkpoints else 0)
    else:
        checkpoint = checkpoints[0] if checkpoints else None

    recommended = adapter_base(checkpoint) if checkpoint else None
    if args.model:
        model = Path(args.model).expanduser().resolve()
    elif recommended and recommended.is_dir():
        if sys.stdin.isatty():
            ordered = [recommended, *[path for path in models if path != recommended]]
            options = [(path_label(path, args.model_root), path) for path in ordered]
            model = select_option("基础模型", options, default=0)
            assert model is not None
        else:
            model = recommended
    elif sys.stdin.isatty():
        options = [(path_label(path, args.model_root), path) for path in models]
        model = select_option("基础模型", options, default=0)
        assert model is not None
    else:
        raise ValueError("非交互模式下必须通过 --model 指定基础模型，或选择可推断基础模型的 checkpoint")

    if not (model / "config.json").is_file():
        raise ValueError(f"基础模型目录无效：{model}")
    if checkpoint is not None:
        if not (checkpoint / "adapter_model.safetensors").is_file():
            raise ValueError(f"LoRA checkpoint 目录无效：{checkpoint}")
        if recommended and recommended.exists() and recommended.resolve() != model.resolve() and not args.allow_mismatch:
            raise ValueError(
                "checkpoint 与基础模型不匹配：\n"
                f"  checkpoint 声明：{recommended}\n"
                f"  当前选择：{model}\n"
                "确认兼容时可显式传入 --allow-mismatch。"
            )
    return model, checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="基础模型目录；省略时交互选择")
    parser.add_argument("--checkpoint", help="LoRA checkpoint 目录；使用 none 表示不加载 LoRA")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--swift-env", type=Path, default=DEFAULT_SWIFT_ENV)
    parser.add_argument("--served-name", default="visual-agent-model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES，例如 0 或 0,1")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="启用 vLLM 图编译；默认 eager 启动更适合临时交互会话",
    )
    parser.add_argument("--allow-mismatch", action="store_true")
    parser.add_argument("--list", action="store_true", help="列出本地模型和 checkpoint 后退出")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        model, checkpoint = choose_paths(args)
    except ValueError as exc:
        print(f"deploy-model: {exc}", file=sys.stderr)
        return 2

    swift = args.swift_env / "bin" / "swift"
    if not swift.is_file():
        print(f"deploy-model: swift executable not found: {swift}", file=sys.stderr)
        return 2
    if args.tensor_parallel_size < 1:
        print("deploy-model: tensor parallel size must be positive", file=sys.stderr)
        return 2

    command = [
        str(swift), "deploy",
        "--model", str(model),
        "--infer_backend", "vllm",
        "--served_model_name", args.served_name,
        "--enable_thinking", "false",
        "--host", args.host,
        "--port", str(args.port),
        "--vllm_tensor_parallel_size", str(args.tensor_parallel_size),
        "--vllm_gpu_memory_utilization", str(args.gpu_memory_utilization),
        "--vllm_max_model_len", str(args.max_model_len),
        "--vllm_enforce_eager", str(not args.compile).lower(),
    ]
    if checkpoint is not None:
        command.extend(["--adapters", str(checkpoint), "--vllm_max_lora_rank", str(adapter_rank(checkpoint))])

    deployment = {
        "status": "starting",
        "started_at": now(),
        "stopped_at": None,
        "model": str(model),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "served_name": args.served_name,
        "host": args.host,
        "port": args.port,
        "gpu": args.gpu,
        "tensor_parallel_size": args.tensor_parallel_size,
        "max_model_len": args.max_model_len,
        "enforce_eager": not args.compile,
        "pid": None,
    }
    write_state(deployment)
    print("\n即将启动本地 vLLM：")
    print(f"  基础模型：{model}")
    print(f"  checkpoint：{checkpoint or '无'}")
    print(f"  接口：http://{args.host}:{args.port}/v1")
    print(f"  服务名：{args.served_name}")
    print("  停止：在当前终端按 Ctrl+C\n")

    environment = os.environ.copy()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        environment.pop(name, None)
    environment.update({
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MODELSCOPE_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": args.gpu,
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
    process: subprocess.Popen[str] | None = None
    return_code = 1
    try:
        process = subprocess.Popen(command, env=environment, text=True)
        deployment.update({"status": "running", "pid": process.pid})
        write_state(deployment)
        return_code = process.wait()
    except KeyboardInterrupt:
        if process and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                return_code = process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                return_code = process.wait(timeout=10)
    finally:
        deployment.update({
            "status": "stopped" if return_code in {0, -signal.SIGINT} else "failed",
            "stopped_at": now(),
            "return_code": return_code,
        })
        write_state(deployment)
    # Ctrl+C is the normal lifecycle for an intentionally foreground service.
    return 0 if return_code == -signal.SIGINT else return_code


if __name__ == "__main__":
    raise SystemExit(main())
