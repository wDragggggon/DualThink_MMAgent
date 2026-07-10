"use strict";

const state = {
  file: null,
  ranges: [],
  currentIndex: 0,
  currentRaw: "",
  currentParsed: null,
  currentExpanded: null,
  decodedPaths: new Set(),
  view: "tree",
  pageSize: 80,
  labelCache: new Map(),
  nested: true,
  loadingToken: 0,
};

const elements = Object.fromEntries(
  [
    "fileInput", "openButton", "emptyOpenButton", "themeButton", "fileName", "fileMeta",
    "progressBar", "recordCount", "recordList", "pagePrev", "pageNext", "pageLabel",
    "recordPrev", "recordNext", "recordJump", "nestedToggle", "findInput", "collapseButton",
    "expandButton", "copyButton", "identityPrimary", "identitySecondary", "viewerBody",
    "dropZone", "treeView", "jsonView", "rawView", "errorView", "statusText", "nestedCount", "toast",
  ].map((id) => [id, document.getElementById(id)])
);

const viewTabs = [...document.querySelectorAll(".view-tab")];

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let unit = units[0];
  for (let index = 1; index < units.length && value >= 1024; index += 1) {
    value /= 1024;
    unit = units[index];
  }
  return `${value.toFixed(value >= 10 ? 1 : 2)} ${unit}`;
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("visible");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => elements.toast.classList.remove("visible"), 1500);
}

function setStatus(message) {
  elements.statusText.textContent = message;
}

function isJsonCandidate(value) {
  if (typeof value !== "string") return false;
  const trimmed = value.trim();
  return (
    trimmed.length >= 2 &&
    ((trimmed.startsWith("{") && trimmed.endsWith("}")) ||
      (trimmed.startsWith("[") && trimmed.endsWith("]")))
  );
}

function expandNestedJson(value, path = "$", depth = 0) {
  if (depth > 8) return value;
  const rawTextField = /\.(stdout|stderr|content)$/.test(path);
  if (typeof value === "string" && !rawTextField && isJsonCandidate(value)) {
    try {
      const parsed = JSON.parse(value);
      state.decodedPaths.add(path);
      return expandNestedJson(parsed, path, depth + 1);
    } catch {
      return value;
    }
  }
  if (Array.isArray(value)) {
    return value.map((item, index) => expandNestedJson(item, `${path}[${index}]`, depth + 1));
  }
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [
        key,
        expandNestedJson(item, `${path}.${key}`, depth + 1),
      ])
    );
  }
  return value;
}

function valueType(value) {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  return typeof value;
}

function looksLikeCode(value) {
  if (typeof value !== "string" || !value.includes("\n")) return false;
  return /(^|\n)\s*(import |from |def |class |if __name__|SELECT |# )/m.test(value) || value.split("\n").length > 8;
}

function appendBadge(parent, text, className) {
  const badge = document.createElement("span");
  badge.className = className;
  badge.textContent = text;
  parent.appendChild(badge);
}

function renderPrimitive(parent, key, value, path) {
  const row = document.createElement("div");
  row.className = "primitive-row";
  const keyElement = document.createElement("span");
  keyElement.className = "tree-key";
  keyElement.textContent = key;
  row.appendChild(keyElement);

  const type = valueType(value);
  if (looksLikeCode(value)) {
    const details = document.createElement("details");
    details.className = "code-details";
    const summary = document.createElement("summary");
    summary.textContent = `${value.split("\n").length} 行文本`;
    const pre = document.createElement("pre");
    pre.className = "code-block";
    pre.textContent = value;
    details.append(summary, pre);
    row.appendChild(details);
  } else {
    const valueElement = document.createElement("span");
    valueElement.className = `primitive-value ${type}`;
    valueElement.textContent = type === "string" ? value : type === "null" ? "null" : String(value);
    row.appendChild(valueElement);
  }
  if (state.decodedPaths.has(path)) appendBadge(keyElement, "nested", "nested-badge");
  parent.appendChild(row);
}

function renderTreeNode(parent, key, value, path, depth = 0, root = false) {
  const type = valueType(value);
  if (type !== "object" && type !== "array") {
    renderPrimitive(parent, key, value, path);
    return;
  }

  const details = document.createElement("details");
  details.className = `tree-node${root ? " tree-root" : ""}`;
  details.open = depth < 2;
  const summary = document.createElement("summary");
  summary.className = "tree-summary";
  const keyElement = document.createElement("span");
  keyElement.className = "tree-key";
  keyElement.textContent = key;
  summary.appendChild(keyElement);
  appendBadge(summary, type, `type-badge ${type}`);
  appendBadge(summary, `${type === "array" ? value.length : Object.keys(value).length}`, "tree-count");
  if (state.decodedPaths.has(path)) appendBadge(summary, "nested", "nested-badge");
  details.appendChild(summary);

  const entries = type === "array" ? value.map((item, index) => [String(index), item]) : Object.entries(value);
  for (const [childKey, childValue] of entries) {
    const childPath = type === "array" ? `${path}[${childKey}]` : `${path}.${childKey}`;
    renderTreeNode(details, childKey, childValue, childPath, depth + 1);
  }
  parent.appendChild(details);
}

function identityFor(record, index) {
  if (!record || typeof record !== "object") return [`记录 #${index + 1}`, valueType(record)];
  const primary =
    record.trajectory_id || record.sample_id || record.task_id || record.problem_id ||
    record.id || `记录 #${index + 1}`;
  const secondary =
    record.scenario || record.metadata?.scenario || record.category ||
    (Array.isArray(record.messages) ? record.messages.map((item) => item.role).join(" → ") : "");
  return [String(primary), String(secondary || "")];
}

function renderCurrent() {
  const hasRecord = state.currentParsed !== null;
  elements.dropZone.hidden = hasRecord;
  elements.treeView.hidden = !hasRecord || state.view !== "tree";
  elements.jsonView.hidden = !hasRecord || state.view !== "json";
  elements.rawView.hidden = !hasRecord || state.view !== "raw";
  elements.errorView.hidden = true;
  if (!hasRecord) return;

  if (state.view === "tree") {
    elements.treeView.replaceChildren();
    renderTreeNode(elements.treeView, "$", state.currentExpanded, "$", 0, true);
  } else if (state.view === "json") {
    elements.jsonView.textContent = JSON.stringify(state.currentExpanded, null, 2);
  } else {
    elements.rawView.textContent = state.currentRaw;
  }
  elements.nestedCount.textContent = state.decodedPaths.size
    ? `已展开 ${state.decodedPaths.size} 个嵌套 JSON`
    : "";
}

function showParseError(error, raw) {
  state.currentParsed = null;
  state.currentExpanded = null;
  elements.dropZone.hidden = true;
  elements.treeView.hidden = true;
  elements.jsonView.hidden = true;
  elements.rawView.hidden = true;
  elements.errorView.hidden = false;
  elements.errorView.textContent = `${error.message}\n\n${raw.slice(0, 12000)}`;
  elements.identityPrimary.textContent = `记录 #${state.currentIndex + 1}`;
  elements.identitySecondary.textContent = "JSON 解析失败";
}

async function readRecord(index) {
  const [start, end] = state.ranges[index];
  return state.file.slice(start, end).text();
}

async function loadRecord(index, refreshList = true) {
  if (!state.file || index < 0 || index >= state.ranges.length) return;
  const token = ++state.loadingToken;
  state.currentIndex = index;
  elements.recordJump.value = String(index + 1);
  setStatus(`读取记录 ${index + 1} / ${state.ranges.length}`);
  const raw = await readRecord(index);
  if (token !== state.loadingToken) return;
  state.currentRaw = raw;
  state.decodedPaths = new Set();
  try {
    state.currentParsed = JSON.parse(raw);
    state.currentExpanded = state.nested
      ? expandNestedJson(copyValue(state.currentParsed))
      : copyValue(state.currentParsed);
    const [primary, secondary] = identityFor(state.currentParsed, index);
    elements.identityPrimary.textContent = primary;
    elements.identitySecondary.textContent = secondary;
    state.labelCache.set(index, { primary, secondary });
    renderCurrent();
    setStatus(`记录 ${index + 1} / ${state.ranges.length}`);
  } catch (error) {
    showParseError(error, raw);
    setStatus(`记录 ${index + 1} 解析失败`);
  }
  updateNavigation();
  if (refreshList) renderRecordPage();
}

function copyValue(value) {
  if (typeof structuredClone === "function") return structuredClone(value);
  return JSON.parse(JSON.stringify(value));
}

async function indexJsonl(file) {
  const chunkSize = 2 * 1024 * 1024;
  const ranges = [];
  let lineStart = 0;
  for (let offset = 0; offset < file.size; offset += chunkSize) {
    const end = Math.min(file.size, offset + chunkSize);
    const bytes = new Uint8Array(await file.slice(offset, end).arrayBuffer());
    for (let index = 0; index < bytes.length; index += 1) {
      if (bytes[index] === 10) {
        const lineEnd = offset + index;
        if (lineEnd > lineStart) ranges.push([lineStart, lineEnd]);
        lineStart = lineEnd + 1;
      }
    }
    elements.progressBar.style.width = `${Math.round((end / file.size) * 100)}%`;
    setStatus(`建立行索引 ${Math.round((end / file.size) * 100)}%`);
    await new Promise((resolve) => window.setTimeout(resolve, 0));
  }
  if (lineStart < file.size) ranges.push([lineStart, file.size]);
  return ranges;
}

async function openFile(file) {
  if (!file) return;
  state.file = file;
  state.currentIndex = 0;
  state.currentParsed = null;
  state.currentExpanded = null;
  state.labelCache.clear();
  state.ranges = [];
  elements.fileName.textContent = file.name;
  elements.fileName.title = file.name;
  elements.fileMeta.textContent = `${formatBytes(file.size)} · 正在索引`;
  elements.progressBar.style.width = "0";
  elements.recordList.replaceChildren();
  elements.dropZone.hidden = false;
  elements.dropZone.querySelector("strong").textContent = "正在建立记录索引";

  const extension = file.name.toLowerCase().split(".").pop();
  state.ranges = extension === "json" ? [[0, file.size]] : await indexJsonl(file);
  elements.recordCount.textContent = state.ranges.length.toLocaleString("zh-CN");
  elements.fileMeta.textContent = `${formatBytes(file.size)} · ${state.ranges.length.toLocaleString("zh-CN")} 条`;
  elements.progressBar.style.width = "100%";
  elements.dropZone.querySelector("strong").textContent = "拖放 JSONL / JSON 文件";
  if (!state.ranges.length) {
    setStatus("文件中没有可读取记录");
    updateNavigation();
    return;
  }
  renderRecordPage();
  await loadRecord(0, false);
}

function updateNavigation() {
  const count = state.ranges.length;
  elements.recordPrev.disabled = !count || state.currentIndex <= 0;
  elements.recordNext.disabled = !count || state.currentIndex >= count - 1;
  elements.recordJump.max = String(Math.max(1, count));
  const page = count ? Math.floor(state.currentIndex / state.pageSize) : 0;
  const pages = count ? Math.ceil(count / state.pageSize) : 0;
  elements.pagePrev.disabled = page <= 0;
  elements.pageNext.disabled = page >= pages - 1;
  elements.pageLabel.textContent = `${pages ? page + 1 : 0} / ${pages}`;
}

async function hydrateLabels(start, end, generation) {
  const indices = [];
  for (let index = start; index < end; index += 1) {
    if (!state.labelCache.has(index)) indices.push(index);
  }
  const workers = Array.from({ length: Math.min(8, indices.length) }, async () => {
    while (indices.length) {
      const index = indices.shift();
      try {
        const parsed = JSON.parse(await readRecord(index));
        const [primary, secondary] = identityFor(parsed, index);
        state.labelCache.set(index, { primary, secondary });
      } catch {
        state.labelCache.set(index, { primary: `记录 #${index + 1}`, secondary: "解析失败" });
      }
    }
  });
  await Promise.all(workers);
  if (generation === state.pageGeneration) renderRecordPage(false);
}

function renderRecordPage(loadLabels = true) {
  state.pageGeneration = (state.pageGeneration || 0) + 1;
  const generation = state.pageGeneration;
  const count = state.ranges.length;
  const page = count ? Math.floor(state.currentIndex / state.pageSize) : 0;
  const start = page * state.pageSize;
  const end = Math.min(count, start + state.pageSize);
  const fragment = document.createDocumentFragment();
  for (let index = start; index < end; index += 1) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `record-item${index === state.currentIndex ? " active" : ""}`;
    button.dataset.index = String(index);
    button.setAttribute("role", "option");
    button.setAttribute("aria-selected", index === state.currentIndex ? "true" : "false");
    const number = document.createElement("span");
    number.className = "record-number";
    number.textContent = `#${index + 1}`;
    const content = document.createElement("span");
    const label = document.createElement("div");
    label.className = "record-label";
    const meta = document.createElement("div");
    meta.className = "record-meta";
    const cached = state.labelCache.get(index);
    label.textContent = cached?.primary || "读取中";
    meta.textContent = cached?.secondary || "";
    content.append(label, meta);
    button.append(number, content);
    button.addEventListener("click", () => loadRecord(index));
    fragment.appendChild(button);
  }
  elements.recordList.replaceChildren(fragment);
  updateNavigation();
  if (loadLabels) hydrateLabels(start, end, generation);
}

function setView(view) {
  state.view = view;
  for (const tab of viewTabs) {
    const active = tab.dataset.view === view;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
  }
  renderCurrent();
}

async function copyCurrent() {
  if (state.currentParsed === null) return;
  const text = state.view === "raw" ? state.currentRaw : JSON.stringify(state.currentExpanded, null, 2);
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  showToast("已复制当前记录");
}

function toggleAll(open) {
  if (state.view !== "tree") return;
  for (const details of elements.treeView.querySelectorAll("details")) details.open = open;
}

function changePage(delta) {
  const count = state.ranges.length;
  if (!count) return;
  const page = Math.floor(state.currentIndex / state.pageSize) + delta;
  const target = Math.max(0, Math.min(count - 1, page * state.pageSize));
  loadRecord(target);
}

function handleFind(event) {
  if (event.key !== "Enter" || !elements.findInput.value) return;
  window.find(elements.findInput.value, false, false, true, false, true, false);
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("jsonl-lens-theme", theme);
  } catch {
    // Some browsers disable storage for file:// pages; the current theme still works.
  }
}

elements.openButton.addEventListener("click", () => elements.fileInput.click());
elements.emptyOpenButton.addEventListener("click", () => elements.fileInput.click());
elements.fileInput.addEventListener("change", () => openFile(elements.fileInput.files[0]));
elements.recordPrev.addEventListener("click", () => loadRecord(state.currentIndex - 1));
elements.recordNext.addEventListener("click", () => loadRecord(state.currentIndex + 1));
elements.pagePrev.addEventListener("click", () => changePage(-1));
elements.pageNext.addEventListener("click", () => changePage(1));
elements.recordJump.addEventListener("change", () => {
  const index = Number(elements.recordJump.value) - 1;
  loadRecord(Math.max(0, Math.min(state.ranges.length - 1, index)));
});
elements.nestedToggle.addEventListener("change", () => {
  state.nested = elements.nestedToggle.checked;
  state.decodedPaths = new Set();
  state.currentExpanded = state.nested
    ? expandNestedJson(copyValue(state.currentParsed))
    : copyValue(state.currentParsed);
  renderCurrent();
});
elements.collapseButton.addEventListener("click", () => toggleAll(false));
elements.expandButton.addEventListener("click", () => toggleAll(true));
elements.copyButton.addEventListener("click", copyCurrent);
elements.findInput.addEventListener("keydown", handleFind);
elements.themeButton.addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});
for (const tab of viewTabs) tab.addEventListener("click", () => setView(tab.dataset.view));

for (const target of [document.body, elements.dropZone]) {
  target.addEventListener("dragover", (event) => {
    event.preventDefault();
    elements.dropZone.classList.add("dragging");
  });
  target.addEventListener("dragleave", () => elements.dropZone.classList.remove("dragging"));
  target.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    elements.dropZone.classList.remove("dragging");
    const file = event.dataTransfer.files[0];
    if (file) openFile(file);
  });
}

document.addEventListener("keydown", (event) => {
  if (event.target.matches("input, textarea")) return;
  if (event.key === "ArrowLeft") loadRecord(state.currentIndex - 1);
  if (event.key === "ArrowRight") loadRecord(state.currentIndex + 1);
});

let savedTheme = "light";
try {
  savedTheme = localStorage.getItem("jsonl-lens-theme") || "light";
} catch {
  savedTheme = "light";
}
applyTheme(savedTheme);
updateNavigation();
