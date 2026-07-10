# Data

当前只保留可用于新 Agent 主线的基础任务集：

```text
local_automl_or_tasks/
  MANIFEST.json
  MANIFEST.csv
  problems/LAO_xxx/
    test/        模型可见题面与数据
    benchmark/   私有评估配置与真值
```

旧 SFT-1 的模板扩展题、8K 标签式样本和中间切分文件已删除。新版训练轨迹将在 `agentic_training/data/` 下由新 harness 重新生成，不从旧样本转换。
