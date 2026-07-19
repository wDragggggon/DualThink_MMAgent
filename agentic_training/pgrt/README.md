# PGRT 训练环境

该目录是 Protocol Warm-up 之后的独立 PGRT 控制面。默认配置只允许建题、rollout、TRACE、数据生成、审计和 dry-run，**不会启动正式 LoRA**。

## 固定设计

- Adaptive Probe：15 个方向、150 个算法或任务子族、每族 3 个不同实例，共 450 题。
- 五折分配：每个子族的 3 个实例分别进入 5 折中的 3 折；每折 90 题、覆盖 15 个方向和 90 个子族。
- 定向数据：每折根据真实错误生成 150 至 300 条单步或双步监督样本，默认 225 条。
- 数据混合：按 Assistant 输出 Token 计算，定向数据 75%，历史正确回放 25%。
- 复测：只重跑当前折的原失败题；原题禁止进入 SFT。
- Regression Guard：独立 20 题、5 个 mini-fold；训练当前折后运行其他四折，共 16 题。
- 不再单设“同族新实例泛化集”；下一 Adaptive Fold 本身承担新实例检验。

## 目录

```text
pgrt/
├── configs/cycle_v1.json     # 五折、生成、Token 配比和 LoRA 配置
├── controller.py             # 可恢复循环状态
├── state.py                  # 状态机与正式训练保护
├── guard.py                  # 20 题 Regression Guard
├── repair.py                 # 原错误复测清单
├── data_block.py             # 75/25 输出 Token 混合
├── build_training_block.py   # 数据块 CLI
├── environment_check.py      # 模型、checkpoint、Swift/GPU 检查
├── train_fold_lora.sh        # 默认 dry-run 的短 LoRA 脚本
└── gray_test.py              # 不调用模型、不训练的全链路灰度测试
```

每个运行 cycle 会建立 `fold_01` 至 `fold_05`，并为每折分开保存 `rollout/trace/generated/data/training/repair/guard`。所有状态写入 `cycle_state.json`，中断后可恢复。

## 初始化与灰度

```bash
python3 -m agentic_training.pgrt.controller init \
  --root runs/pgrt/cycle_001 \
  --config agentic_training/pgrt/configs/cycle_v1.json

python3 -m agentic_training.pgrt.gray_test --overwrite

bash agentic_training/pgrt/train_fold_lora.sh
```

最后一条只打印训练计划和 `DRY RUN`。正式训练前必须同时满足：数据块和复测/Guard 门禁通过、配置中的 `formal_training_enabled` 改为 `true`、命令行设置 `PGRT_EXECUTE_TRAINING=1`。灰度阶段不得修改这两个开关。

## 每折执行顺序

1. 使用当前 checkpoint rollout 当前 Adaptive Fold。
2. TRACE PGRT 模式让教师输出 `skill/error/priority`，并按 90 题频率校准 priority。
3. 生成不同题库实例，由教师完成真实解题；Harness 执行并通过公开约束后抽取 1 至 2 个动作。
4. 按 Assistant 输出 Token 加入 25% 历史正确回放，构建无验证 split 的短训练块。
5. 短 LoRA 续训。
6. 重跑当前折的原失败题，再运行其他四个 Guard mini-fold 的 16 题。
7. 接受或回滚 checkpoint，然后进入下一折。

教师元数据保存在私有索引，不进入模型可见消息。Adaptive Probe 原题只用于复测，不进入定向训练数据；Frozen Benchmark 不参与整个循环。
