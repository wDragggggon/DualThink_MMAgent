const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const ui = {
  form: $('#task-form'),
  error: $('#form-error'),
  start: $('#start-button'),
  cancel: $('#cancel-button'),
  picker: $('#session-picker'),
  timeline: $('#timeline'),
  empty: $('#trace-empty'),
  phaseStrip: $('#phase-strip'),
  phaseIcon: $('#phase-icon'),
  phaseLabel: $('#phase-label'),
  phaseDetail: $('#phase-detail'),
};

const phaseLabels = {
  queued: ['排队中', '等待可用的本地模型执行槽位。'],
  initializing: ['初始化工作区', '正在复制公开输入并创建可恢复会话。'],
  thinking: ['模型决策中', '模型正在根据当前状态选择下一动作。'],
  validating: ['协议校验', '正在检查模型输出 JSON 与动作 Schema。'],
  executing: ['执行动作', 'Harness 正在隔离环境中执行本轮动作。'],
  finalizing: ['整理结果', '正在收集轨迹、质量门与最终产物。'],
  cancelling: ['正在停止', '当前模型调用结束后会终止会话。'],
  completed: ['任务完成', '结果文件和中文报告已经生成。'],
  stopped: ['会话已停止', '任务未满足完整结束条件。'],
  interrupted: ['会话中断', '服务重启前的轨迹和文件仍然保留。'],
  error: ['运行失败', '查看错误详情并检查模型服务或运行环境。'],
};

const actionSymbols = { read: 'R', write: 'W', run: '▶', finish: '✓' };
let currentSessionId = '';
let currentState = null;
let source = null;
let elapsedTimer = null;
let pollTimer = null;

function escapeText(value) {
  return String(value ?? '');
}

function lines(value) {
  return value.split(/\r?\n/).map((item) => item.trim()).filter(Boolean);
}

function humanBytes(bytes) {
  const number = Number(bytes || 0);
  if (number < 1024) return `${number} B`;
  if (number < 1024 ** 2) return `${(number / 1024).toFixed(1)} KiB`;
  return `${(number / 1024 ** 2).toFixed(1)} MiB`;
}

function elapsed(createdAt) {
  if (!createdAt) return '00:00';
  const seconds = Math.max(0, Math.floor((Date.now() - Date.parse(createdAt)) / 1000));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const rest = seconds % 60;
  return hours > 0
    ? `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(rest).padStart(2, '0')}`
    : `${String(minutes).padStart(2, '0')}:${String(rest).padStart(2, '0')}`;
}

function compactElapsed(createdAt) {
  if (!createdAt) return '0 秒';
  const seconds = Math.max(0, Math.floor((Date.now() - Date.parse(createdAt)) / 1000));
  if (seconds < 60) return `${seconds} 秒`;
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  return `${minutes} 分 ${rest} 秒`;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
  });
  let body = {};
  try { body = await response.json(); } catch (_) {}
  if (!response.ok) throw new Error(body.error || `${response.status} ${response.statusText}`);
  return body;
}

async function loadConfig() {
  try {
    const config = await api('/api/config');
    const deployed = config.deployment || {};
    const modelPath = deployed.model ? deployed.model.split('/').filter(Boolean).pop() : config.model;
    const checkpoint = deployed.checkpoint ? deployed.checkpoint.split('/').filter(Boolean).pop() : '无 LoRA';
    $('#model-name').textContent = `${modelPath} · ${checkpoint} · ${config.sandbox}`;
    const status = $('#model-status');
    status.className = `status-pill ${config.model_health.online ? 'online' : 'offline'}`;
    status.lastElementChild.textContent = config.model_health.online
      ? `模型在线 · ${config.model_health.latency_ms} ms`
      : '模型离线';
  } catch (error) {
    $('#model-name').textContent = '配置读取失败';
  }
}

async function loadSessions() {
  try {
    const { sessions } = await api('/api/sessions');
    const selected = ui.picker.value;
    ui.picker.replaceChildren(new Option('新会话', ''));
    sessions.forEach((item) => {
      const title = item.task?.title || item.session_id;
      const label = `${title} · ${item.status}`;
      ui.picker.add(new Option(label, item.session_id));
    });
    ui.picker.value = selected;
  } catch (_) {}
}

function actionText(action) {
  if (!action) return '';
  if (action.type === 'read') return action.paths.join('\n');
  if (action.type === 'run') return action.cmd;
  if (action.type === 'write') return `${action.path}\n${action.description || ''}`;
  if (action.type === 'finish') return action.path;
  return JSON.stringify(action, null, 2);
}

function observationText(observation) {
  if (!observation) return '';
  const parts = [];
  const results = observation.results || {};
  if (results.cmd) parts.push(`$ ${results.cmd}`);
  if (results.exit_code !== undefined && results.exit_code !== null) parts.push(`exit_code: ${results.exit_code}`);
  if (results.stdout) parts.push(`stdout:\n${results.stdout}`);
  if (results.stderr) parts.push(`stderr:\n${results.stderr}`);
  return parts.join('\n\n') || (observation.ok ? '动作执行成功。' : '动作执行失败。');
}

function createStep(event) {
  const output = event.output || {};
  const action = output.action || {};
  const observation = event.environment_result || {};
  const item = document.createElement('li');
  item.className = `trace-step ${observation.ok ? 'ok' : 'failed'}`;

  const number = document.createElement('span');
  number.className = 'step-number';
  number.textContent = String(Number(event.turn_id || 0) + 1);
  item.append(number);

  const card = document.createElement('article');
  card.className = 'step-card';
  const head = document.createElement('div');
  head.className = 'step-head';
  const actionName = document.createElement('span');
  actionName.className = 'action-name';
  const symbol = document.createElement('span');
  symbol.className = 'action-symbol';
  symbol.textContent = actionSymbols[action.type] || '?';
  actionName.append(symbol, document.createTextNode(action.type || 'unknown'));
  const status = document.createElement('span');
  status.className = 'step-status';
  status.textContent = observation.ok ? '成功' : '失败';
  head.append(actionName, status);

  const body = document.createElement('div');
  body.className = 'step-body';
  const reason = document.createElement('p');
  reason.className = 'reason';
  reason.textContent = output.reason || '';
  const actionBlock = document.createElement('div');
  actionBlock.className = 'action-block';
  actionBlock.textContent = actionText(action);
  body.append(reason, actionBlock);

  const details = document.createElement('details');
  details.className = 'observation';
  const summary = document.createElement('summary');
  summary.textContent = `环境反馈 · ${observation.ok ? 'ok' : 'error'}`;
  const pre = document.createElement('pre');
  pre.textContent = observationText(observation);
  details.append(summary, pre);
  body.append(details);

  if ((event.files_changed || []).length) {
    const chips = document.createElement('div');
    chips.className = 'changed-files';
    event.files_changed.forEach((path) => {
      const chip = document.createElement('span');
      chip.className = 'file-chip';
      chip.textContent = path;
      chips.append(chip);
    });
    body.append(chips);
  }
  card.append(head, body);
  item.append(card);
  return item;
}

function renderTimeline(events) {
  const existing = ui.timeline.children.length;
  if (existing === events.length && currentState?.revision === Number(ui.timeline.dataset.revision || -1)) return;
  ui.timeline.replaceChildren(...events.map(createStep));
  ui.timeline.dataset.revision = String(currentState?.revision || 0);
  ui.empty.hidden = events.length > 0;
  if (events.length && ['running', 'queued'].includes(currentState?.status)) {
    ui.timeline.lastElementChild?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function renderFiles(files) {
  const list = $('#file-list');
  $('#file-count').textContent = String(files.length);
  if (!files.length) {
    const empty = document.createElement('li');
    empty.className = 'muted';
    empty.textContent = '暂无文件';
    list.replaceChildren(empty);
    return;
  }
  const nodes = files.map((file) => {
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = `/api/sessions/${encodeURIComponent(currentSessionId)}/file?path=${encodeURIComponent(file.path)}`;
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = file.path;
    link.title = file.path;
    const size = document.createElement('small');
    size.textContent = humanBytes(file.bytes);
    item.append(link, size);
    return item;
  });
  list.replaceChildren(...nodes);
}

function renderFinal(final, events) {
  const report = $('#tab-report');
  if (final?.report) {
    const pre = document.createElement('pre');
    pre.className = 'report-content';
    pre.textContent = final.report;
    report.replaceChildren(pre);
  } else {
    const empty = document.createElement('div');
    empty.className = 'result-empty';
    empty.textContent = '最终报告将在任务完成后显示。';
    report.replaceChildren(empty);
  }

  const result = $('#tab-result');
  if (final?.table?.length) {
    const wrap = document.createElement('div');
    wrap.className = 'result-table-wrap';
    const table = document.createElement('table');
    table.className = 'result-table';
    const [header, ...rows] = final.table;
    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    header.forEach((cell) => {
      const th = document.createElement('th');
      th.textContent = cell;
      headRow.append(th);
    });
    thead.append(headRow);
    const tbody = document.createElement('tbody');
    rows.forEach((row) => {
      const tr = document.createElement('tr');
      row.forEach((cell) => {
        const td = document.createElement('td');
        td.textContent = cell;
        tr.append(td);
      });
      tbody.append(tr);
    });
    table.append(thead, tbody);
    wrap.append(table);
    result.replaceChildren(wrap);
  } else if (final?.result_preview) {
    const pre = document.createElement('pre');
    pre.className = 'raw-json';
    pre.textContent = final.result_preview;
    result.replaceChildren(pre);
  } else {
    const empty = document.createElement('div');
    empty.className = 'result-empty';
    empty.textContent = '结果文件尚未生成。';
    result.replaceChildren(empty);
  }

  const raw = $('#tab-raw');
  if (events.length) {
    const pre = document.createElement('pre');
    pre.className = 'raw-json';
    pre.textContent = JSON.stringify(events, null, 2);
    raw.replaceChildren(pre);
  } else {
    const empty = document.createElement('div');
    empty.className = 'result-empty';
    empty.textContent = '暂无轨迹。';
    raw.replaceChildren(empty);
  }
}

function renderPhase(state) {
  const [label, defaultDetail] = phaseLabels[state.phase] || [state.phase || '未知状态', ''];
  const running = ['queued', 'running'].includes(state.status);
  const success = state.status === 'completed';
  ui.phaseStrip.className = `phase-strip ${running ? 'running' : success ? 'success' : state.status === 'idle' ? 'idle' : 'failure'}`;
  ui.phaseIcon.textContent = running ? '●' : success ? '✓' : state.status === 'idle' ? '○' : '!';
  ui.phaseLabel.textContent = label;
  let detail = state.error || state.terminal_detail || defaultDetail;
  if (state.status === 'running' && state.phase === 'thinking') {
    const turn = Number(state.active?.turn_id ?? state.turn_id ?? 0) + 1;
    const startedAt = state.active?.started_at || state.phase_started_at || state.updated_at;
    detail = `第 ${turn} 轮正在生成，已等待 ${compactElapsed(startedAt)}。长代码动作可能需要一至数分钟。`;
  }
  ui.phaseDetail.textContent = detail;
}

function renderState(state) {
  currentState = state;
  currentSessionId = state.session_id;
  $('#trace-title').textContent = state.task?.title || '执行轨迹';
  $('#turn-counter').textContent = `${state.turn_id || 0} / ${state.max_turns || 0}`;
  $('#progress-bar').style.width = `${Math.min(100, ((state.turn_id || 0) / Math.max(1, state.max_turns || 1)) * 100)}%`;
  $('#session-id').textContent = state.session_id || '-';
  $('#terminal-badge').textContent = state.status || 'unknown';
  $('#terminal-badge').className = `terminal-badge ${['queued', 'running'].includes(state.status) ? 'running' : state.status === 'completed' ? 'success' : 'failure'}`;
  const passed = state.quality_gate?.passed;
  $('#quality-gate').textContent = passed === true ? 'PASS' : passed === false ? 'FAIL' : '-';
  ui.cancel.disabled = !['queued', 'running'].includes(state.status);
  ui.start.disabled = ['queued', 'running'].includes(state.status);
  renderPhase(state);
  renderTimeline(state.events || []);
  renderFiles(state.files || []);
  renderFinal(state.final || {}, state.events || []);
  if (elapsedTimer) clearInterval(elapsedTimer);
  const updateElapsed = () => {
    $('#elapsed-time').textContent = elapsed(state.created_at);
    if (currentState) renderPhase(currentState);
  };
  updateElapsed();
  elapsedTimer = setInterval(updateElapsed, 1000);
}

function stopStreaming() {
  if (source) source.close();
  source = null;
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = null;
}

function connect(sessionId) {
  stopStreaming();
  currentSessionId = sessionId;
  source = new EventSource(`/api/sessions/${encodeURIComponent(sessionId)}/events`);
  source.addEventListener('state', (event) => {
    const state = JSON.parse(event.data);
    renderState(state);
    if (!['queued', 'running'].includes(state.status)) {
      stopStreaming();
      loadSessions();
    }
  });
  source.onerror = () => {
    source?.close();
    source = null;
    if (!pollTimer) {
      pollTimer = setInterval(async () => {
        try {
          const state = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
          renderState(state);
          if (!['queued', 'running'].includes(state.status)) stopStreaming();
        } catch (_) {}
      }, 1500);
    }
  };
}

ui.form.addEventListener('submit', async (event) => {
  event.preventDefault();
  ui.error.textContent = '';
  ui.start.disabled = true;
  const payload = {
    title: $('#task-title').value.trim(),
    problem: $('#task-problem').value.trim(),
    goal: $('#task-goal').value.trim(),
    input_paths: lines($('#task-files').value),
    constraints: lines($('#task-constraints').value),
    result_path: $('#result-path').value.trim(),
    result_fields: $('#result-fields').value.split(',').map((item) => item.trim()).filter(Boolean),
    report_path: $('#report-path').value.trim(),
    max_turns: Number($('#max-turns').value),
  };
  try {
    const state = await api('/api/sessions', { method: 'POST', body: JSON.stringify(payload) });
    renderState(state);
    await loadSessions();
    ui.picker.value = state.session_id;
    connect(state.session_id);
  } catch (error) {
    ui.error.textContent = error.message;
    ui.start.disabled = false;
  }
});

ui.cancel.addEventListener('click', async () => {
  if (!currentSessionId) return;
  try {
    renderState(await api(`/api/sessions/${encodeURIComponent(currentSessionId)}/cancel`, { method: 'POST', body: '{}' }));
  } catch (error) {
    ui.error.textContent = error.message;
  }
});

ui.picker.addEventListener('change', async () => {
  const sessionId = ui.picker.value;
  if (!sessionId) return;
  try {
    const state = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
    renderState(state);
    if (['queued', 'running'].includes(state.status)) connect(sessionId);
  } catch (error) {
    ui.error.textContent = error.message;
  }
});

$('#reset-button').addEventListener('click', () => {
  stopStreaming();
  currentSessionId = '';
  currentState = null;
  ui.form.reset();
  $('#task-title').value = '交互式 Python 求解任务';
  $('#result-path').value = 'submission/results.csv';
  $('#report-path').value = 'submission/report.md';
  $('#max-turns').value = '16';
  ui.error.textContent = '';
  ui.start.disabled = false;
  ui.cancel.disabled = true;
  ui.timeline.replaceChildren();
  ui.empty.hidden = false;
  $('#trace-title').textContent = '等待任务';
  $('#turn-counter').textContent = '0 / 0';
  $('#progress-bar').style.width = '0%';
  $('#session-id').textContent = '-';
  $('#elapsed-time').textContent = '00:00';
  $('#quality-gate').textContent = '-';
  $('#terminal-badge').textContent = '等待';
  $('#terminal-badge').className = 'terminal-badge idle';
  renderPhase({ status: 'idle', phase: 'idle' });
  renderFiles([]);
  renderFinal({}, []);
  ui.picker.value = '';
});

$$('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    $$('.tab').forEach((item) => {
      const active = item === tab;
      item.classList.toggle('active', active);
      item.setAttribute('aria-selected', String(active));
    });
    $$('.tab-content').forEach((panel) => panel.classList.remove('active'));
    $(`#tab-${tab.dataset.tab}`).classList.add('active');
  });
});

Promise.all([loadConfig(), loadSessions()]);
setInterval(loadConfig, 15_000);
