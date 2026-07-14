# SFT3 Targeted 数据管线

本目录针对 checkpoint-468 在 90 道隔离 Benchmark 上暴露的通用失败模式构建后续 SFT 数据，但不会把任何 Benchmark 题目、隐藏答案或私有 verifier 放入训练集。

## 数据来源

1. 生成 600 个新实例，覆盖 60 个算法族。
2. 使用 `checkpoint-468` 在真实 harness 中每题 rollout 两次，保留最长且最有用的一条真实轨迹。
3. GPT-5.6 Luna 只接收公开题面、学生动作和真实 stdout/stderr，逐步修正轨迹。
4. 修正版在本地空工作区重放；只有产物齐全、主程序成功、独立自检成功且隔离 verifier 通过的轨迹才能进入数据集。
5. 从通过轨迹中抽取 4,500 条单步或相邻双步样本。

## 分布

| 训练焦点 | 样本数 | 比例 |
|---|---:|---:|
| JSON Schema 与动作状态转换 | 675 | 15% |
| 数据画像后进入核心求解 | 675 | 15% |
| 真实报错定位与修复闭环 | 900 | 20% |
| 约束建模、可行性和最优性检查 | 900 | 20% |
| 报告与执行证据一致性 | 450 | 10% |
| 广分布正确样本与完整闭环 | 900 | 20% |

任务划分为 train/valid/test = 540/30/30，样本划分为 4050/225/225。划分单位是完整算法族：54 个算法族只进入训练集，3 个只进入验证集，3 个只进入测试集。同一基础问题的全部步骤天然只属于一个 split。

## 运行

```bash
mkdir -p agentic_training/sft3_targeted/logs
tmux new-session -d -s sft3_data \
  "cd /newhome2/wenlong/project/DualThink_MMAgent && bash agentic_training/sft3_targeted/scripts/run_data_pipeline.sh 2>&1 | tee agentic_training/sft3_targeted/logs/pipeline.log"
```

查看状态：

```bash
python agentic_training/sft3_targeted/scripts/status.py
cat agentic_training/sft3_targeted/reports/PIPELINE_STATUS.md
```

若教师服务发生短时网络故障，可运行 `scripts/retry_teacher_and_build.sh`。它会等待当前教师轮结束，只重试未通过任务，随后重新构建并审计数据集。

最终训练文件位于：

- `data/dataset/messages/train.jsonl`
- `data/dataset/messages/valid.jsonl`
- `data/dataset/messages/test.jsonl`
- `data/dataset/DATASET_REPORT.md`
- `data/QUALITY_AUDIT.md`
