# 本地化 AutoML + 运筹优化 Benchmark

本目录包含 60 道中文合成任务。模型只能读取每题的 `test/`，独立评估器读取 `benchmark/`。

```text
problems/LAO_001/
  test/
    test.json
    data/*.csv
  benchmark/
    benchmark.json
    private/*
```

总清单见 `MANIFEST.json` 和 `MANIFEST.csv`。
