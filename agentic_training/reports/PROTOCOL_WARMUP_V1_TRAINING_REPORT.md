# Protocol Warm-up V1 LoRA 训练报告

## 1. 实验结论

本轮从 Qwen3.5-4B Base 启动双卡 LoRA，目标是建立自然语言任务状态到 `reason + action` JSON 的协议基础，并只对 Assistant 输出 token 计算因果语言模型损失。最终运行于 2026-07-17 20:09:26 开始，22:28:34 正常结束，完成 2 epoch、250 个优化 step。

- 汇总训练 loss：`0.58421745`。
- 最终验证 loss：`0.68319654`。
- 最终验证 Token Accuracy：`0.84898409`。
- 从 step 50 到 step 250，验证 loss 由 `0.79218638` 降至 `0.68319654`，下降 13.76%。
- 同期验证 Token Accuracy 由 83.09% 升至 84.90%，提高 1.81 个百分点。
- 五次验证均持续改善，尚未出现验证指标反转；step 200 到 250 的增益已经明显变小，模型接近本轮 SFT 的收益平台。
- 当前结论仅覆盖 teacher-forcing 下的输出 token 建模能力。JSON 合法率、动作选择、代码执行和任务完成率必须由独立 Harness Benchmark 测量。

## 2. 数据版本与划分

数据目录为 `agentic_training/data/protocol_warmup_v1/`，由 600 道公开任务的完整轨迹按轮拆分得到。所有轮次按任务整体划分，未把同一任务拆到训练集和验证集两侧。

| 项目 | 数值 |
|---|---:|
| 来源任务 | 600 |
| 训练任务 | 570 |
| 验证任务 | 30 |
| 原始逐轮样本 | 2,209 |
| 原始训练样本 | 2,101 |
| 原始验证样本 | 108 |
| 训练覆盖子族 | 150 |
| 验证覆盖子族 | 30 |
| 测试集 | 未构建 |

训练覆盖 15 个方向、150 个算法或任务子族；验证集覆盖全部 15 个方向、4 种数据结构和 4 类目标，且验证子族均已在训练集中出现。本阶段验证的是已见能力分布上的协议泛化，不承担最终未见任务测试职责。

动作分布如下：

| 动作 | 样本数 |
|---|---:|
| `read` | 309 |
| `write` | 693 |
| `run` | 610 |
| `finish` | 597 |

数据还包含 84 条真实错误反馈后的正确修复样本，其中 58 条为 `write` 修复、26 条为读取相关源码后再决策。模型输出只保留 `reason` 与 `action`，没有 `state_delta`。完整数据审计见 `agentic_training/data/protocol_warmup_v1/DATASET_REPORT.md` 和 `AUDIT_REPORT.md`。

## 3. Token 长度与训练过滤

训练使用 `max_length=4096` 和 `truncation_strategy=delete`，超过长度上限的样本整条删除，不截断代码或 JSON 尾部。

| 划分 | 原始样本 | 实际样本 | 保留率 | Token 长度均值 ± 标准差 | 最小值 | 最大值 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 2,101 | 1,995 | 94.95% | 1,802.49 ± 875.18 | 649 | 4,090 |
| Valid | 108 | 102 | 94.44% | 1,688.86 ± 780.93 | 675 | 3,686 |
| 合计 | 2,209 | 2,097 | 94.93% | - | - | - |

共过滤 112 条超长样本。训练未启用 packing，右侧 padding，完整数据由 Swift 预先 tokenization。

## 4. 模型、环境与并行方式

| 项目 | 配置 |
|---|---|
| Base 模型 | Qwen3.5-4B |
| 本地模型路径 | `/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B` |
| 模板 | `qwen3_5` |
| 任务 | Causal LM SFT |
| GPU | 2 × NVIDIA RTX 4090，DDP 两进程 |
| Python | 3.10.20 |
| PyTorch | 2.11.0+cu129 |
| CUDA 构建版本 | 12.9 |
| Transformers | 5.12.1 |
| PEFT | 0.19.1 |
| Datasets | 4.8.4 |
| ModelScope Swift | 4.3.1 |
| 精度 | BF16 |
| Attention | SDPA |
| Gradient checkpointing | 开启 |
| Thinking 模式 | 关闭 |

训练脚本显式启用 Hugging Face/Transformers 离线模式，并清除 HTTP/HTTPS/ALL proxy，因此模型训练本身不依赖本地 VPN 或云端监控。

## 5. LoRA 与优化配置

| 参数 | 数值 |
|---|---|
| Tuner | PEFT LoRA |
| Target modules | `all-linear`，实际匹配语言模型线性投影层 |
| Rank | 32 |
| Alpha | 64 |
| Dropout | 0.05 |
| Bias | none |
| Vision/Aligner | 冻结 |
| 每卡训练 batch | 1 |
| GPU 数 | 2 |
| 梯度累积 | 8 |
| 有效全局 batch | 16 |
| Epoch | 2 |
| Optimizer | `adamw_torch_fused` |
| Adam beta | 0.9 / 0.95 |
| Adam epsilon | 1e-8 |
| 初始学习率 | 8e-5 |
| Scheduler | cosine |
| Warm-up | 5% |
| Weight decay | 0.1 |
| 梯度裁剪 | 1.0 |
| Seed / data seed | 42 / 42 |
| 评估间隔 | 50 step |
| 保存间隔 | 50 step |
| 日志间隔 | 1 step |

1,995 条训练样本在有效全局 batch 16 下每 epoch 约 125 step，因此 2 epoch 对应 250 step。

## 6. Loss 与标签掩码

损失为 token-level causal cross-entropy，但只监督 Assistant 输出：

- System 和 User 输入 token 的 label 为 `-100`，不参与 loss。
- Assistant 输出中的 `reason` 与 `action` JSON 参与 loss。
- `loss_scale=default+ignore_empty_think`，空 thinking 前缀不参与有效训练目标。
- `average_tokens_across_devices=true`，双卡按有效监督 token 聚合。
- `acc_strategy=token`，日志中的 Accuracy 是 teacher-forcing 下的下一个监督 token 命中率，不是完整 JSON、完整序列或任务成功率。

## 7. 训练过程

分阶段训练窗口如下，均为对应区间逐 step 指标的算术平均：

| Step 区间 | Train Loss | Train Token Accuracy | Grad Norm |
|---|---:|---:|---:|
| 1–25 | 0.7860 | 80.67% | 0.7083 |
| 51–75 | 0.6805 | 81.99% | 0.5721 |
| 101–125 | 0.5926 | 83.85% | 0.5259 |
| 151–175 | 0.5257 | 85.35% | 0.6196 |
| 201–225 | 0.4901 | 86.19% | 0.5618 |
| 226–250 | 0.4994 | 86.00% | 0.5991 |

训练后段 loss 已进入平台并存在正常 batch 波动。最低单 step 训练 loss 为 `0.37824357`（step 182）；最高单 step训练 Token Accuracy 为 `0.88923960`（step 243）。这些单 batch 极值不用于选择 checkpoint。

![训练 Loss](assets/protocol_warmup_v1/train_loss.png)

![训练 Token Accuracy](assets/protocol_warmup_v1/train_token_acc.png)

![梯度范数](assets/protocol_warmup_v1/train_grad_norm.png)

![学习率](assets/protocol_warmup_v1/train_learning_rate.png)

## 8. 验证结果与 checkpoint 选择

| Step | Epoch | Eval Loss | Eval Token Accuracy |
|---:|---:|---:|---:|
| 50 | 0.401 | 0.79218638 | 83.09% |
| 100 | 0.802 | 0.72479844 | 84.16% |
| 150 | 1.201 | 0.69782495 | 84.59% |
| 200 | 1.602 | 0.68524641 | 84.82% |
| 250 | 2.000 | **0.68319654** | **84.90%** |

五个评估点的验证 loss 单调下降，step 250 为最低验证 loss，因此最终保留 `checkpoint-250`。最后 50 step 的提升很小：验证 loss 仅下降约 0.30%，Token Accuracy 提高约 0.08 个百分点。这说明继续追加同分布 SFT 的边际收益已经较低。

![验证 Loss](assets/protocol_warmup_v1/eval_loss.png)

![验证 Token Accuracy](assets/protocol_warmup_v1/eval_token_acc.png)

## 9. 性能与稳定性

| 指标 | 数值 |
|---|---:|
| 总运行时间 | 8,296.51 秒（2 小时 18 分 16 秒） |
| 平均优化 step 时间 | 33.18 秒 |
| Train samples/s | 0.481 |
| Train steps/s | 0.030 |
| 日志报告峰值显存 | 22.26 GiB/GPU |
| 总 FLOPs | 1.71097e17 |

最终运行中没有 OOM、NaN、Inf、梯度持续爆炸或 NCCL 失败。初次启动曾在 step 41 收到外部 `SIGHUP`，当时尚未保存首个 checkpoint；该次运行已经作废。随后由用户 SSH 内的独立 GNU Screen 重新启动，完成全部训练。该事故属于进程托管问题，不属于模型或优化不稳定。

## 10. 保留产物

本机保留的可复用训练目录：

```text
agentic_training/artifacts/protocol_warmup_v1_qwen35_4b_lora_retry1/
├── checkpoint-250/          # 最终 LoRA、优化器、调度器和 Trainer 状态
├── best -> checkpoint-250
├── last -> checkpoint-250
├── args.json
├── logging.jsonl
├── train.log
├── runs/                    # TensorBoard 事件
└── images/                  # Swift 自动生成曲线
```

`checkpoint-250/adapter_model.safetensors` 为最终 LoRA 权重，大小 259,794,448 bytes。完整 checkpoint 约 744 MiB，包含约 520 MiB 的优化器状态，可用于继续训练。模型权重和原始训练日志受 `.gitignore` 管理，不推送到 Git 远端；本报告、曲线、训练脚本和数据构建代码进入版本库。

## 11. 局限与下一步

当前验证使用 gold 历史输出进行 teacher forcing，因此不能回答模型是否会：

- 自主生成合法 JSON 与 Action Schema。
- 在多轮状态中选择正确的 `read/write/run/finish`。
- 生成并修复可执行代码。
- 产出满足公开约束的文件。
- 完成整道任务并获得正确数值结果。

下一步应冻结本 checkpoint，并分别建立可用于 PGRT 误差分析的 Probe Set 和永不回流训练的 Frozen Benchmark。端到端主指标应为任务级 Pass@1，同时报告 Schema 合法率、动作有效率、任务闭环率、产物正确性、无进展率和失败类型分布。
