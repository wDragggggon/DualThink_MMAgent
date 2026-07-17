# 本地训练监控

这是一个完全离线的 Swift/Hugging Face 训练仪表盘。它只读取服务器本地文件，不调用 SwanLab 云端，也不依赖代理或 VPN。

## 支持的数据源

- Hugging Face/Swift 的 `trainer_state.json`
- `logging.jsonl` 或 `metrics.jsonl`
- 包含 Python 字典或 JSON 指标的 `*train*.log`、`trainer.log`、`run.log`
- `nvidia-smi` 提供的 GPU 利用率、显存、温度和功耗

仪表盘绘制训练/验证损失、训练/验证 Token 准确率、梯度范数和学习率曲线。

当同一输出目录包含多个 checkpoint 时，只读取最近更新的 `trainer_state.json`，避免累积历史被重复绘制。

## 后台启动

```bash
cd /newhome2/wenlong/project/DualThink_MMAgent
tools/training_monitor/start.sh /path/to/training/output 8766
```

工具运行在名为 `training-monitor` 的 GNU screen 会话中。关闭 SSH、VS Code、VPN 或本地电脑不会停止它，也不会影响独立运行的训练进程。

查看状态：

```bash
screen -ls
tail -f runs/training_monitor/monitor.log
```

停止：

```bash
tools/training_monitor/stop.sh
```

## 查看网页

仪表盘只监听服务器回环地址。连接服务器后建立端口转发：

```bash
ssh -N -L 8766:127.0.0.1:8766 wenlong@node01
```

然后打开 `http://127.0.0.1:8766`。端口转发断开只会让浏览器暂时看不到页面；后台采集和训练不会停止，重连后可以继续查看全部历史。

## 单次解析检查

```bash
/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python \
  tools/training_monitor/monitor.py \
  --root /path/to/training/output \
  --snapshot
```

训练日志也可以显式指定：

```bash
python tools/training_monitor/monitor.py \
  --root /path/to/training/output \
  --log /path/to/train.log
```
