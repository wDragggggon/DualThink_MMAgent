# 基础任务生成工具

这两个脚本用于重建 `data/local_automl_or_tasks/`：

```bash
python3 tools/data_generation/generate_local_automl_or_tasks.py
python3 tools/data_generation/create_local_automl_or_test_benchmark.py
```

第一步生成内部中间题面和数据；第二步构建最终 `test/benchmark` 盲测结构，并删除中间文件。不要只运行第一步后提交生成结果。
