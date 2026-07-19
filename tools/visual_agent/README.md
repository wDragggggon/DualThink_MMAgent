# Visual Agent

`Visual Agent` 将当前 Protocol Warm-up checkpoint、`agentic_training/harness/` 和一个本地网页控制台连在一起。用户在网页中填写自然语言问题、目标、约束和服务器文件路径后，可以实时查看每轮决策理由、动作、环境反馈、工作文件、质量门、结构化结果和中文最终报告。

## 组成

```text
浏览器
  -> 标准库 HTTP/SSE 服务（tools/visual_agent/app.py）
  -> AgentSession 可恢复状态机
  -> read / write / run / finish
  -> Bubblewrap 或 Docker 隔离执行
  -> 用户当前选择并启动的本地 Swift vLLM
```

网页和 vLLM 都在服务器本地运行，不依赖 SwanLab、外部网站或本地 VPN。浏览器断开不会中止已经提交的会话；会话状态、轨迹和工作区保存在 `runs/visual_agent/sessions/`。模型进程不做后台永久化，由用户每次使用前在终端手动启动。

## 1. 选择模型并启动 vLLM

在第一个服务器终端运行交互选择器：

```bash
cd /newhome2/wenlong/project/DualThink_MMAgent
python3 tools/visual_agent/deploy_model.py
```

选择器会列出本地 LoRA checkpoint。选择 checkpoint 后，它会读取 `adapter_config.json` 推荐对应基础模型；也可以选择“不加载 LoRA”并单独部署基础模型。vLLM 在当前终端前台运行，按 `Ctrl+C` 停止。

临时交互部署默认使用 eager 模式，省去每次更换模型或 checkpoint 后的图编译等待。需要更高的持续吞吐时可增加 `--compile`。

列出可选项但不启动：

```bash
python3 tools/visual_agent/deploy_model.py --list
```

也支持完全显式的非交互启动：

```bash
python3 tools/visual_agent/deploy_model.py \
  --model /home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B \
  --checkpoint agentic_training/artifacts/protocol_warmup_v1_qwen35_4b_lora_retry1/checkpoint-250 \
  --gpu 0
```

## 2. 启动网页

保持第一个终端中的 vLLM 运行，在第二个服务器终端执行：

```bash
tools/visual_agent/start_web.sh
```

网页同样在前台运行，按 `Ctrl+C` 停止。它不会创建 `screen`、守护进程或远程任务。

## 打开网页

在服务器本机访问 `http://127.0.0.1:8780`。从个人电脑访问时建立 SSH 隧道：

```bash
ssh -N -L 8780:127.0.0.1:8780 wenlong@<服务器地址>
```

随后在个人电脑浏览器打开 `http://127.0.0.1:8780`。

## 输入边界

- 文件路径可以是项目根目录下的绝对路径或相对路径。
- 服务只允许复制 `/newhome2/wenlong/project/DualThink_MMAgent` 内的普通文件。
- 单个文件上限为 256 MiB，每个任务最多 12 个输入文件。
- 模型生成的命令默认由 Bubblewrap 隔离执行并禁用网络。
- 下一动作使用 vLLM JSON Schema 约束解码，避免长代码中的引号和换行破坏动作格式。
- 结果字段留空时 Harness 只要求结果 CSV 非空且数值有限；填写字段后会严格检查字段顺序。

## 可选配置

模型 GPU、端口和上下文通过 `deploy_model.py` 参数配置；网页端口通过 `VISUAL_AGENT_PORT=8781 tools/visual_agent/start_web.sh` 配置。

常用配置：

| 配置 | 默认值 | 作用 |
|---|---|---|
| `deploy_model.py --gpu` | `0` | vLLM 使用的物理 GPU |
| `deploy_model.py --port` | `8011` | OpenAI 兼容接口端口 |
| `VISUAL_AGENT_PORT` | `8780` | 网页端口 |
| `deploy_model.py --max-model-len` | `16384` | vLLM 最大上下文长度 |
| `deploy_model.py --gpu-memory-utilization` | `0.88` | vLLM 显存利用率上限 |
| `AGENT_HARNESS_SANDBOX` | `bubblewrap` | `bubblewrap` 或 `docker` |
