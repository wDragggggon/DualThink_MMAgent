# PGRT 灰度测试报告

- 状态：**通过**。
- Adaptive Probe：450 题，5 折均为 90 题；每折覆盖 15 个方向。
- TRACE：90 条模拟信号完成频率校准，20% 的 strategy 为 high，8.89% 的 protocol 为 medium。
- 定向生成计划：225 条，来源题库与 Probe 题库哈希不同。
- 历史回放：按 Assistant 输出计量，灰度实际占比 24.92%。
- 原错误修复：只生成复测清单，明确标记禁止进入训练。
- Regression Guard：20 题拆为 5 个 4 题 mini-fold；每轮运行其他四折，共 16 题。
- 训练保护：配置关闭正式训练，状态机拒绝进入 trained；训练脚本仅完成 dry-run。

本次没有启动 vLLM、教师 API 或 LoRA；它验证的是题库、Fold、TRACE 信号、回放规划、Token 配比、复测隔离、Guard 和训练开关之间的接口。Base、checkpoint、Swift 与 system prompt 路径已检查；受限沙箱不暴露 GPU，随后在宿主环境运行 `environment_check --require-gpus`，已确认两张 GPU 可见且全部环境检查通过。
