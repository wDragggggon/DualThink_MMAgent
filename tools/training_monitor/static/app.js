const palette = {
  loss: "#d05a34",
  eval_loss: "#2869a7",
  grad_norm: "#8b5da7",
  learning_rate: "#14805e",
  token_accuracy: "#14805e",
  eval_token_accuracy: "#b77913",
};

const $ = (id) => document.getElementById(id);
const fmt = (value, digits = 5) => {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return "--";
  const number = Number(value);
  if (number !== 0 && (Math.abs(number) < 1e-4 || Math.abs(number) >= 1e5)) return number.toExponential(3);
  return number.toLocaleString("zh-CN", { maximumFractionDigits: digits });
};

function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { context, width: rect.width, height: rect.height };
}

function drawChart(canvas, records, series) {
  const { context: ctx, width, height } = prepareCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const padding = { top: 12, right: 16, bottom: 27, left: 54 };
  const pointsBySeries = series.map(({ key, color }) => ({
    key,
    color,
    points: records.filter((item) => item[key] !== undefined).map((item) => ({ x: Number(item.step), y: Number(item[key]) })),
  }));
  const all = pointsBySeries.flatMap((item) => item.points);

  if (!all.length) {
    ctx.fillStyle = "#8a959b";
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("等待指标", width / 2, height / 2);
    return;
  }

  let xMin = Math.min(...all.map((point) => point.x));
  let xMax = Math.max(...all.map((point) => point.x));
  let yMin = Math.min(...all.map((point) => point.y));
  let yMax = Math.max(...all.map((point) => point.y));
  if (xMin === xMax) xMax = xMin + 1;
  if (yMin === yMax) { yMin -= Math.abs(yMin || 1) * 0.05; yMax += Math.abs(yMax || 1) * 0.05; }
  const yPad = (yMax - yMin) * 0.08;
  yMin -= yPad;
  yMax += yPad;

  const plotW = width - padding.left - padding.right;
  const plotH = height - padding.top - padding.bottom;
  const xPos = (value) => padding.left + ((value - xMin) / (xMax - xMin)) * plotW;
  const yPos = (value) => padding.top + (1 - (value - yMin) / (yMax - yMin)) * plotH;

  ctx.strokeStyle = "#e4e9ec";
  ctx.fillStyle = "#738087";
  ctx.font = "10px ui-monospace, monospace";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const y = padding.top + (plotH * i) / 4;
    const value = yMax - ((yMax - yMin) * i) / 4;
    ctx.beginPath(); ctx.moveTo(padding.left, y); ctx.lineTo(width - padding.right, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(fmt(value, 3), padding.left - 7, y + 3);
  }
  ctx.textAlign = "left"; ctx.fillText(fmt(xMin, 0), padding.left, height - 7);
  ctx.textAlign = "right"; ctx.fillText(fmt(xMax, 0), width - padding.right, height - 7);

  pointsBySeries.forEach(({ points, color }) => {
    if (!points.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.lineJoin = "round";
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = xPos(point.x); const y = yPos(point.y);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    const last = points.at(-1);
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(xPos(last.x), yPos(last.y), 3, 0, Math.PI * 2); ctx.fill();
  });
}

function renderGpu(gpus) {
  $("gpuCount").textContent = String(gpus.length);
  if (!gpus.length) {
    $("gpuList").innerHTML = '<p class="empty">等待 GPU 信息</p>';
    return;
  }
  $("gpuList").innerHTML = gpus.map((gpu) => {
    const memory = gpu.memory_total ? (gpu.memory_used * 100) / gpu.memory_total : 0;
    return `<div class="gpu-row">
      <strong>GPU ${gpu.index}</strong>
      <div><div class="gpu-bar"><i style="width:${Math.min(100, memory)}%"></i></div></div>
      <span class="gpu-meta">${fmt(gpu.memory_used, 0)} / ${fmt(gpu.memory_total, 0)} MB</span>
      <span></span><small>${gpu.name} · 利用率 ${fmt(gpu.utilization, 0)}%</small>
      <span class="gpu-meta">${fmt(gpu.temperature, 0)}°C</span>
    </div>`;
  }).join("");
}

function render(data) {
  const latest = {
    ...data.latest,
    eval_token_accuracy: data.latest.eval_token_accuracy ?? data.latest.eval_token_acc,
  };
  const records = data.records.map((item) => ({
    ...item,
    eval_token_accuracy: item.eval_token_accuracy ?? item.eval_token_acc,
  }));
  const names = { waiting: "等待", active: "训练中", completed: "已完成", idle: "无更新" };
  $("status").className = `status ${data.state}`;
  $("status").innerHTML = `<i></i>${names[data.state] || data.state}`;
  $("rootPath").textContent = data.root;
  $("progress").textContent = data.progress === null ? "--" : `${fmt(data.progress, 1)}%`;
  $("step").textContent = data.max_steps ? `step ${data.step} / ${data.max_steps}` : `step ${data.step || "--"}`;
  $("loss").textContent = fmt(latest.loss);
  $("tokenAccuracy").textContent = fmt(latest.token_accuracy);
  $("evalTokenAccuracy").textContent = `eval ${fmt(latest.eval_token_accuracy)}`;
  $("gradNorm").textContent = fmt(latest.grad_norm);
  $("learningRate").textContent = fmt(latest.learning_rate);
  $("epoch").textContent = fmt(latest.epoch, 3);
  $("lossLatest").textContent = `train ${fmt(latest.loss)} · eval ${fmt(latest.eval_loss)}`;
  $("accuracyLatest").textContent = `train ${fmt(latest.token_accuracy)} · eval ${fmt(latest.eval_token_accuracy)}`;
  $("gradLatest").textContent = fmt(latest.grad_norm);
  $("lrLatest").textContent = fmt(latest.learning_rate);
  $("sourceCount").textContent = String(data.sources.length);
  $("sources").innerHTML = data.sources.length
    ? data.sources.map((source) => `<li>${source}</li>`).join("")
    : '<li class="empty">尚未发现训练指标</li>';
  $("logTail").textContent = data.log_tail || "等待日志输出...";
  $("updatedAt").textContent = data.updated_at ? new Date(data.updated_at * 1000).toLocaleString("zh-CN") : "--";
  renderGpu(data.gpus);
  drawChart($("lossChart"), records, [
    { key: "loss", color: palette.loss },
    { key: "eval_loss", color: palette.eval_loss },
  ]);
  drawChart($("accuracyChart"), records, [
    { key: "token_accuracy", color: palette.token_accuracy },
    { key: "eval_token_accuracy", color: palette.eval_token_accuracy },
  ]);
  drawChart($("gradChart"), records, [{ key: "grad_norm", color: palette.grad_norm }]);
  drawChart($("lrChart"), records, [{ key: "learning_rate", color: palette.learning_rate }]);
}

async function refresh() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    render(await response.json());
  } catch (error) {
    $("status").className = "status idle";
    $("status").innerHTML = "<i></i>连接中断";
  }
}

$("refresh").addEventListener("click", refresh);
window.addEventListener("resize", () => refresh());
refresh();
setInterval(refresh, 3000);
