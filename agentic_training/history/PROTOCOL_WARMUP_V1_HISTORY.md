# Protocol Warm-up V1 历史归档

## 数据重建

- 原始公开题：600 道，覆盖 15 个方向、150 个算法或任务子族。
- 旧轨迹在清洁题面和新版 Runtime 中重放后，330 条可迁移，270 条必须重新求解；直接迁移率 55.0%。
- 可迁移轨迹的 330 条 reason 均完成 GPT-5.4 精炼并重放通过。
- 中间重建曾得到 2,269 条样本（2,159/110）；随后删除 `state_delta`、未来状态、冗余上下文和超长命令，最终训练版本为 2,209 条（2,101/108）。
- 训练前 4,096 token 过滤后，实际使用 1,995 条训练样本和 102 条验证样本。

数据清洁原则与最终格式见 `agentic_training/TRAINING_LOG.md`；完整训练参数和曲线见 `agentic_training/reports/PROTOCOL_WARMUP_V1_TRAINING_REPORT.md`。

## 训练结论

- Base：Qwen3.5-4B；双 RTX 4090；BF16 LoRA，rank 32、alpha 64、dropout 0.05。
- 只对 Assistant 输出 Token 计算 loss；全局有效 batch 16；2 epoch、250 step。
- 最终验证 loss 0.6832，Token Accuracy 84.90%；`checkpoint-250` 为最低验证 loss checkpoint。
- 训练过程没有 OOM、NaN、持续梯度爆炸或 NCCL 失败。一次早期运行受外部 SIGHUP 中断，重启后完整结束。
- 同分布验证已接近平台，后续不继续堆同质 Warm-up 样本，转入 PGRT。

## 运行痕迹处置

旧的 `runs/gpt54_protocol_rebuild_v2/` 包含逐任务会话、翻译缓存和临时状态，总体结论已在本页和训练报告固化；清理后不再作为当前流水线输入。训练监控的两个本地 HTTP 服务只展示已完成训练，已停止；监控工具源码保留，后续实验可重新启动。可视化 Agent 的临时会话删除，工具源码继续保留。

旧 `tools/trajectory_distillation/` 和 `tools/data_generation/` 分别是 Protocol Warm-up V1 的一次性蒸馏流水线和早期基础题生成器。它们的最终数据契约、数量和结论已固化到当前数据、训练日志和本归档；PGRT 不调用这两个目录，因此清理源码以避免与当前题库生成和回放入口并存。

当前保留的二进制基线是：

```text
agentic_training/artifacts/protocol_warmup_v1_qwen35_4b_lora_retry1/checkpoint-250
```

PGRT 以此 checkpoint 为初始化权重，不继承旧数据重建会话状态。
