# JSONL Lens

完全离线的 JSONL / NDJSON / JSON 可视化工具，支持递归展开 `messages[].content` 中的嵌套 JSON 字符串。

直接打开：

```bash
xdg-open tools/jsonl_viewer/index.html
```

也可以在文件管理器中双击 `index.html`。页面通过文件选择器或拖放读取本地文件，不会上传数据。

功能包括：

- 按字节流式建立 JSONL 行索引，按需读取单条记录。
- 树视图、递归格式化 JSON 和原始行视图。
- 嵌套 JSON 字符串自动解析，可随时关闭。
- 记录分页、前后跳转、编号跳转、当前记录查找和复制。
- 代码与长文本折叠展示，支持明暗主题和移动端布局。

推荐查看：

```text
agentic_training/data/sft1/messages/train.jsonl
agentic_training/data/sft1/trajectories.jsonl
```
