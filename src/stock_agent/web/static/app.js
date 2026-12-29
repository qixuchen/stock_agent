/* Stock Agent Workbench Frontend */

const ARTIFACT_TO_STAGE = {
  "01a_core.md": "1a",
  "01b_history.md": "1b",
  "01_market.md": "1b",
  "01_data.md": "1c",
  "01d_audit.md": "1d",
  "02_assumptions.md": "2",
  "03_model.py": "3",
  "03_valuation.md": "3",
  "04_report.md": "4",
};

const STAGE_PRIMARY_ARTIFACT = {
  "1a": "01a_core.md",
  "1b": "01b_history.md",
  "1c": "01_data.md",
  "1d": "01d_audit.md",
  "2": "02_assumptions.md",
  "3": "03_valuation.md",
  "4": "04_report.md",
};

const PIPELINE_STATUS_LABELS = {
  idle: { text: "待运行", cls: "badge-muted" },
  running: { text: "运行中...", cls: "badge-running" },
  awaiting_checkpoint_1: { text: "等待检查点 1", cls: "badge-cp" },
  awaiting_checkpoint_2: { text: "等待检查点 2", cls: "badge-cp" },
  completed: { text: "已完成", cls: "badge-ok" },
  blocked: { text: "BLOCKED 已中止", cls: "badge-blocked" },
  error: { text: "执行出错", cls: "badge-error" },
};

const state = {
  meta: null,
  runs: [],
  currentRunId: null,
  currentRun: null,
  artifacts: [],
  currentArtifact: "01a_core.md",
  artifactContent: "",
  mode: "preview", // preview | edit
  dirty: false,
  modelOutput: "",
  eventSource: null,
};

const $ = (sel) => document.querySelector(sel);

function showToast(msg, duration = 2600) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), duration);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* Lightweight GFM Markdown renderer (zero external CDN dependency) */
function renderMarkdown(md) {
  if (!md) return "";
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let i = 0;

  function inline(text) {
    let s = escapeHtml(text);
    // Inline code
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Links
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    // Bold & italic
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    // Provenance tags
    s = s.replace(/\[事实\]/g, '<span class="tag-fact">[事实]</span>');
    s = s.replace(/\[计算\]/g, '<span class="tag-calc">[计算]</span>');
    s = s.replace(/\[第三方\]/g, '<span class="tag-third">[第三方]</span>');
    return s;
  }

  // Highlight top STATUS line
  if (lines.length && /^\s*STATUS\s*[:：]\s*(OK|PARTIAL|BLOCKED)/i.test(lines[0])) {
    const m = lines[0].match(/STATUS\s*[:：]\s*(OK|PARTIAL|BLOCKED)/i);
    const kind = m ? m[1].toLowerCase() : "ok";
    out.push(`<div class="status-callout ${kind}">${escapeHtml(lines[0])}</div>`);
    i = 1;
  }

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block
    if (/^```/.test(line.trim())) {
      const lang = line.trim().slice(3).trim();
      const codeLines = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i].trim())) {
        codeLines.push(lines[i]);
        i++;
      }
      i++; // skip closing fence
      out.push(`<pre><code class="lang-${escapeHtml(lang)}">${escapeHtml(codeLines.join("\n"))}</code></pre>`);
      continue;
    }

    // Blank line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^(\s*[-*_]\s*){3,}$/.test(line)) {
      out.push("<hr />");
      i++;
      continue;
    }

    // Headings
    const hm = line.match(/^(#{1,4})\s+(.*)$/);
    if (hm) {
      const lvl = hm[1].length;
      out.push(`<h${lvl}>${inline(hm[2])}</h${lvl}>`);
      i++;
      continue;
    }

    // GFM Table
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(lines[i + 1])
    ) {
      const parseRow = (rowStr) => {
        let trimmed = rowStr.trim();
        if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
        if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
        return trimmed.split("|").map((c) => c.trim());
      };
      const headers = parseRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
        bodyRows.push(parseRow(lines[i]));
        i++;
      }
      let tbl = '<div class="table-scroll"><table><thead><tr>';
      for (const h of headers) tbl += `<th>${inline(h)}</th>`;
      tbl += "</tr></thead><tbody>";
      for (const row of bodyRows) {
        tbl += "<tr>";
        for (let c = 0; c < headers.length; c++) {
          tbl += `<td>${inline(row[c] ?? "")}</td>`;
        }
        tbl += "</tr>";
      }
      tbl += "</tbody></table></div>";
      out.push(tbl);
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const qLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i++;
      }
      out.push(`<blockquote>${qLines.map(inline).join("<br />")}</blockquote>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*•]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(`<li>${inline(lines[i].replace(/^\s*[-*•]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${inline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // Paragraph
    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4}\s|```|\s*[-*•]\s+|\s*\d+\.\s+|\s*>)/.test(lines[i])
    ) {
      pLines.push(lines[i]);
      i++;
    }
    out.push(`<p>${pLines.map(inline).join("<br />")}</p>`);
  }

  return out.join("\n");
}

function formatTime(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch {
    return "";
  }
}

/* Load metadata & runs */
async function init() {
  state.meta = await api("/api/meta");
  updateSettingsIndicator(state.meta.settings);
  await loadRuns();
  if (state.runs.length > 0) {
    await selectRun(state.runs[0].run_id);
  }
}

function updateSettingsIndicator(settings) {
  const dot = $("#llm-status-dot");
  if (settings && settings.llm_api_key_configured) {
    dot.className = "dot dot-ok";
    dot.title = `已配置模型: ${settings.llm_model}`;
  } else {
    dot.className = "dot dot-warn";
    dot.title = "尚未配置 LLM_API_KEY";
  }
}

async function loadRuns() {
  const data = await api("/api/runs");
  state.runs = data.runs || [];
  renderRunsList();
}

function renderRunsList() {
  const container = $("#runs-list");
  if (!state.runs.length) {
    container.innerHTML = '<div class="empty-hint">暂无分析任务</div>';
    return;
  }
  container.innerHTML = state.runs
    .map((r) => {
      const active = r.run_id === state.currentRunId ? "active" : "";
      const pInfo = PIPELINE_STATUS_LABELS[r.pipeline_status] || PIPELINE_STATUS_LABELS.idle;
      return `
        <div class="run-item ${active}" data-run-id="${escapeHtml(r.run_id)}">
          <div class="run-item-top">
            <span class="run-ticker">${escapeHtml(r.ticker)}</span>
            <button class="run-del-btn" data-del-run="${escapeHtml(r.run_id)}" title="删除任务">&times;</button>
          </div>
          <div class="run-company">${escapeHtml(r.company)}</div>
          <div class="run-meta">
            <span class="badge ${pInfo.cls}">${pInfo.text}</span>
            <span>${escapeHtml((r.updated_at || "").slice(5, 16).replace("T", " "))}</span>
          </div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".run-item").forEach((el) => {
    el.addEventListener("click", (e) => {
      if (e.target.closest(".run-del-btn")) return;
      selectRun(el.dataset.runId);
    });
  });

  container.querySelectorAll(".run-del-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const id = btn.dataset.delRun;
      if (!confirm(`确定删除分析任务 ${id} 及其全部产物吗？`)) return;
      await api(`/api/runs/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (state.currentRunId === id) {
        state.currentRunId = null;
        state.currentRun = null;
        closeEventStream();
        $("#workspace").classList.add("hidden");
        $("#empty-state").classList.remove("hidden");
      }
      await loadRuns();
      showToast("任务已删除");
    });
  });
}

async function selectRun(runId) {
  if (state.dirty && !confirm("当前文件有未保存的修改，确认切换任务吗？")) return;
  state.dirty = false;
  state.currentRunId = runId;
  await refreshCurrentRun();
  connectEventStream(runId);
  renderRunsList();
}

async function refreshCurrentRun() {
  if (!state.currentRunId) return;
  const data = await api(`/api/runs/${encodeURIComponent(state.currentRunId)}`);
  state.currentRun = data.run;
  state.currentRun.is_running = data.is_running;
  state.artifacts = data.artifacts || [];
  state.modelOutput = data.model_output || "";

  $("#empty-state").classList.add("hidden");
  $("#workspace").classList.remove("hidden");

  renderHeader();
  renderStepper();
  renderCheckpoints();
  renderArtifactTabs();
  renderRecentLogs(data.recent_events || []);

  // Auto-select latest existing artifact on initial open if current does not exist
  const curMeta = state.artifacts.find((a) => a.filename === state.currentArtifact);
  if (!curMeta || !curMeta.exists) {
    const latestExisting = [...state.artifacts].reverse().find((a) => a.exists);
    if (latestExisting) state.currentArtifact = latestExisting.filename;
  }
  await loadArtifact(state.currentArtifact);
}

function renderHeader() {
  const r = state.currentRun;
  $("#ws-title").textContent = `${r.company} (${r.ticker})`;
  $("#ws-run-id").textContent = r.run_id;

  const pInfo = PIPELINE_STATUS_LABELS[r.pipeline_status] || PIPELINE_STATUS_LABELS.idle;
  const badge = $("#ws-pipeline-badge");
  badge.textContent = pInfo.text;
  badge.className = `badge ${pInfo.cls}`;

  const primaryBtn = $("#btn-primary-action");
  const cancelBtn = $("#btn-cancel-run");

  if (r.is_running || r.pipeline_status === "running") {
    primaryBtn.classList.add("hidden");
    cancelBtn.classList.remove("hidden");
  } else {
    primaryBtn.classList.remove("hidden");
    cancelBtn.classList.add("hidden");
    if (r.pipeline_status === "awaiting_checkpoint_1") {
      primaryBtn.textContent = "确认数据，运行阶段 2";
      primaryBtn.dataset.action = "phase_2";
    } else if (r.pipeline_status === "awaiting_checkpoint_2") {
      primaryBtn.textContent = "确认参数，运行阶段 3 & 4";
      primaryBtn.dataset.action = "phase_3";
    } else if (r.pipeline_status === "error" && r.current_stage) {
      const lbl = (state.meta.stages[r.current_stage] || {}).label || r.current_stage;
      if (r.current_stage === "3") {
        primaryBtn.textContent = "重试阶段 3 & 4";
        primaryBtn.dataset.action = "phase_3";
      } else {
        primaryBtn.textContent = `重试阶段 ${lbl}`;
        primaryBtn.dataset.action = `retry:${r.current_stage}`;
      }
    } else if (r.pipeline_status === "completed") {
      primaryBtn.textContent = "下载 04_report.md";
      primaryBtn.dataset.action = "download_report";
    } else {
      primaryBtn.textContent = "运行 1A → 1D（至检查点 1）";
      primaryBtn.dataset.action = "phase_1";
    }
  }

  const alertBar = $("#global-alert");
  if (r.error_message) {
    alertBar.textContent = r.error_message;
    alertBar.className = `alert-bar ${r.pipeline_status === "blocked" ? "warn" : "error"}`;
  } else {
    alertBar.className = "alert-bar hidden";
  }
}

function renderStepper() {
  const el = $("#pipeline-stepper");
  const r = state.currentRun;
  const order = state.meta.stage_order;
  const stagesMeta = state.meta.stages;
  const html = [];

  for (const sid of order) {
    const sm = stagesMeta[sid];
    const st = r.stages[sid] || { status: "pending" };
    const isSelected = ARTIFACT_TO_STAGE[state.currentArtifact] === sid;
    let statusBadge = "";
    if (st.status === "running") {
      statusBadge = '<span class="badge badge-running">运行中</span>';
    } else if (st.artifact_status === "OK") {
      statusBadge = '<span class="badge badge-ok">OK</span>';
    } else if (st.artifact_status === "PARTIAL") {
      statusBadge = '<span class="badge badge-partial">PARTIAL</span>';
    } else if (st.artifact_status === "BLOCKED") {
      statusBadge = '<span class="badge badge-blocked">BLOCKED</span>';
    } else if (st.status === "error") {
      statusBadge = '<span class="badge badge-error">错误</span>';
    }

    html.push(`
      <div class="step-card ${st.status} ${isSelected ? "active" : ""}" data-stage="${sid}" title="${escapeHtml(sm.description)}">
        <span class="step-code">${escapeHtml(sm.label)}</span>
        <span class="step-title">${escapeHtml(sm.title)}</span>
        ${statusBadge}
      </div>
    `);

    if (sm.checkpoint_after === "checkpoint_1") {
      const waitCls = r.pipeline_status === "awaiting_checkpoint_1" ? "waiting" : "";
      html.push(`<div class="step-cp ${waitCls}">◆ 检查点 1</div>`);
    } else if (sm.checkpoint_after === "checkpoint_2") {
      const waitCls = r.pipeline_status === "awaiting_checkpoint_2" ? "waiting" : "";
      html.push(`<div class="step-cp ${waitCls}">◆ 检查点 2</div>`);
    } else if (sid !== "4") {
      html.push('<span class="arrow">→</span>');
    }
  }

  el.innerHTML = html.join("");
  el.querySelectorAll(".step-card").forEach((card) => {
    card.addEventListener("click", () => {
      const targetArt = STAGE_PRIMARY_ARTIFACT[card.dataset.stage];
      if (targetArt) loadArtifact(targetArt);
    });
  });
}

function renderCheckpoints() {
  const r = state.currentRun;
  const cp1 = $("#cp1-banner");
  const cp2 = $("#cp2-banner");

  const showCp1 = r.pipeline_status === "awaiting_checkpoint_1";
  const showCp2 = r.pipeline_status === "awaiting_checkpoint_2";
  cp1.classList.toggle("hidden", !showCp1);
  cp2.classList.toggle("hidden", !showCp2);

  if (showCp2) {
    const cfg = r.stage3_config || {};
    $("#s3-target-return").value = cfg.target_return_pct ?? 10;
    $("#s3-margin-safety").value = cfg.margin_of_safety_pct ?? 30;
    $("#s3-overrides").value = cfg.company_overrides || "";
  }
}

function renderArtifactTabs() {
  const el = $("#artifact-tabs");
  el.innerHTML = state.artifacts
    .map((a) => {
      const active = a.filename === state.currentArtifact ? "active" : "";
      let dotCls = "";
      if (a.status === "OK") dotCls = "ok";
      else if (a.status === "PARTIAL") dotCls = "partial";
      else if (a.status === "BLOCKED") dotCls = "blocked";
      else if (a.exists) dotCls = "exists";
      const lock = a.isolated_from_1c_2 ? " 🔒" : "";
      return `
        <button class="art-tab ${active}" data-file="${escapeHtml(a.filename)}" type="button">
          <span class="art-dot ${dotCls}"></span>
          <span>${escapeHtml(a.filename)}${lock}</span>
        </button>
      `;
    })
    .join("");

  el.querySelectorAll(".art-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      if (state.dirty && !confirm("当前文件有未保存的修改，确认切换吗？")) return;
      state.dirty = false;
      loadArtifact(tab.dataset.file);
    });
  });
}

async function loadArtifact(filename) {
  state.currentArtifact = filename;
  renderArtifactTabs();
  renderStepper();

  const meta = state.artifacts.find((a) => a.filename === filename) || { exists: false };
  $("#current-artifact-name").textContent = filename;
  $("#current-artifact-isolation").classList.toggle("hidden", !meta.isolated_from_1c_2);

  const stEl = $("#current-artifact-status");
  if (!meta.exists) {
    stEl.textContent = "未生成";
    stEl.className = "badge badge-muted";
  } else if (meta.status === "OK") {
    stEl.textContent = "STATUS: OK";
    stEl.className = "badge badge-ok";
  } else if (meta.status === "PARTIAL") {
    stEl.textContent = `STATUS: PARTIAL${meta.reason ? " · " + meta.reason.slice(0, 32) : ""}`;
    stEl.className = "badge badge-partial";
  } else if (meta.status === "BLOCKED") {
    stEl.textContent = `STATUS: BLOCKED${meta.reason ? " · " + meta.reason.slice(0, 32) : ""}`;
    stEl.className = "badge badge-blocked";
  } else {
    stEl.textContent = `${meta.size} bytes`;
    stEl.className = "badge badge-muted";
  }

  const stageId = ARTIFACT_TO_STAGE[filename];
  $("#btn-rerun-stage").textContent = `重跑阶段 ${state.meta.stages[stageId].label}`;
  $("#btn-rerun-stage").disabled = Boolean(state.currentRun.is_running);

  $("#btn-run-model").classList.toggle("hidden", !(filename === "03_model.py" && meta.exists));
  $("#btn-download-artifact").disabled = !meta.exists;

  if (filename === "03_model.py" && state.modelOutput) {
    $("#model-output-pre").textContent = state.modelOutput;
    $("#model-output-panel").classList.remove("hidden");
  } else {
    $("#model-output-panel").classList.add("hidden");
  }

  if (!meta.exists) {
    state.artifactContent = "";
    setViewMode("preview");
    $("#artifact-preview").innerHTML = `
      <div class="placeholder-box">
        <p><strong>${escapeHtml(filename)}</strong> 尚未生成。</p>
        <p class="muted">点击顶部主按钮按流程推进，或点击右上角「重跑阶段 ${escapeHtml(state.meta.stages[stageId].label)}」单独运行该阶段；也可以切到「编辑」模式手动粘贴内容。</p>
      </div>
    `;
    $("#artifact-editor").value = "";
    return;
  }

  const data = await api(
    `/api/runs/${encodeURIComponent(state.currentRunId)}/artifacts/${encodeURIComponent(filename)}`
  );
  state.artifactContent = data.content || "";
  $("#artifact-editor").value = state.artifactContent;
  renderArtifactBody();
}

function renderArtifactBody() {
  const preview = $("#artifact-preview");
  if (state.currentArtifact.endsWith(".py")) {
    preview.innerHTML = `<pre><code>${escapeHtml(state.artifactContent)}</code></pre>`;
  } else {
    preview.innerHTML = renderMarkdown(state.artifactContent);
  }
}

function setViewMode(mode) {
  state.mode = mode;
  const isEdit = mode === "edit";
  $("#btn-mode-preview").classList.toggle("active", !isEdit);
  $("#btn-mode-edit").classList.toggle("active", isEdit);
  $("#artifact-preview").classList.toggle("hidden", isEdit);
  $("#artifact-editor").classList.toggle("hidden", !isEdit);
  $("#btn-save-artifact").classList.toggle("hidden", !isEdit);
  if (!isEdit) {
    renderArtifactBody();
  }
}

async function saveCurrentArtifact() {
  const content = $("#artifact-editor").value;
  await api(
    `/api/runs/${encodeURIComponent(state.currentRunId)}/artifacts/${encodeURIComponent(state.currentArtifact)}`,
    { method: "PUT", body: JSON.stringify({ content }) }
  );
  state.artifactContent = content;
  state.dirty = false;
  $("#unsaved-indicator").classList.add("hidden");
  await refreshCurrentRun();
  showToast(`已保存 ${state.currentArtifact}`);
}

async function saveStage3Config() {
  const payload = {
    target_return_pct: parseFloat($("#s3-target-return").value || "10"),
    margin_of_safety_pct: parseFloat($("#s3-margin-safety").value || "30"),
    company_overrides: $("#s3-overrides").value || "",
  };
  await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/stage3-config`, {
    method: "PUT",
    body: JSON.stringify(payload),
  });
  showToast("已保存阶段 3 配置");
}

async function startPipeline(action, stageId = null) {
  try {
    await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/start`, {
      method: "POST",
      body: JSON.stringify({ action, stage_id: stageId }),
    });
    showToast("已启动后台执行...");
    await refreshCurrentRun();
    await loadRuns();
  } catch (err) {
    showToast(`启动失败：${err.message}`, 4000);
  }
}

/* SSE Event Streaming */
function closeEventStream() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
}

function connectEventStream(runId) {
  closeEventStream();
  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  es.onmessage = async (ev) => {
    try {
      const evt = JSON.parse(ev.data);
      if (evt.type === "connected") return;
      appendLogEvent(evt);
      if (["state_updated", "stage_complete", "stage_error", "pipeline_paused", "pipeline_cancelled"].includes(evt.type)) {
        await loadRuns();
        if (!state.dirty) {
          await refreshCurrentRun();
        }
      }
    } catch {
      /* ignore keepalive parse errors */
    }
  };
  state.eventSource = es;
}

function renderRecentLogs(events) {
  const stream = $("#log-stream");
  if (!events.length) {
    stream.innerHTML =
      '<div class="log-empty">选择阶段运行后，这里会实时显示工具调用（SEC EDGAR / FRED / yfinance / Python 复算与建模）和模型进度。</div>';
    return;
  }
  stream.innerHTML = "";
  events.forEach(appendLogEvent);
}

function appendLogEvent(evt) {
  const stream = $("#log-stream");
  const empty = stream.querySelector(".log-empty");
  if (empty) empty.remove();

  const div = document.createElement("div");
  let cls = "log-entry";
  let title = `[${evt.stage || "SYS"}] ${evt.type}`;
  let body = "";

  if (evt.type === "stage_start") {
    title = `▶ 启动阶段 ${String(evt.stage).toUpperCase()} (${evt.model || ""})`;
    body = `输入: ${(evt.inputs || []).join(", ") || "无"}`;
  } else if (evt.type === "llm_turn") {
    title = `… 阶段 ${String(evt.stage).toUpperCase()} 第 ${evt.turn} 轮推理`;
  } else if (evt.type === "tool_call") {
    title = `🔧 ${evt.tool}`;
    body = JSON.stringify(evt.args || {});
  } else if (evt.type === "tool_result") {
    title = `↳ ${evt.tool} 返回`;
    body = evt.output_preview || "";
  } else if (evt.type === "stage_complete") {
    cls += " ok";
    title = `✓ 阶段 ${String(evt.stage).toUpperCase()} 完成`;
    body = `产物: ${(evt.written_files || []).join(", ")} | Tokens: ${evt.tokens || 0}`;
  } else if (evt.type === "stage_error") {
    cls += " err";
    title = `✕ 阶段 ${String(evt.stage).toUpperCase()} 出错`;
    body = evt.error || "";
  } else if (evt.type === "stage1_rework_triggered") {
    cls += " err";
    title = `↩ 阶段 1D 质检触发返工（第 ${evt.round || 1} 轮，最多 1 轮）`;
    body = `打回目标: ${(evt.targets || []).map((s) => String(s).toUpperCase()).join(", ")} | 执行路径: ${(evt.rework_sequence || []).map((s) => String(s).toUpperCase()).join(" → ")}`;
  } else if (evt.type === "pipeline_paused") {
    cls += evt.status === "blocked" ? " err" : " ok";
    title = `◆ 流水线状态：${(PIPELINE_STATUS_LABELS[evt.status] || {}).text || evt.status}`;
    body = evt.reason || "";
  } else {
    body = JSON.stringify(evt);
  }

  div.className = cls;
  div.innerHTML = `
    <div class="log-entry-head">
      <span>${escapeHtml(title)}</span>
      <span class="muted" style="font-weight:400;font-size:10.5px;">${formatTime(evt.timestamp)}</span>
    </div>
    ${body ? `<div class="log-entry-body">${escapeHtml(body)}</div>` : ""}
  `;
  stream.appendChild(div);
  stream.scrollTop = stream.scrollHeight;
}

/* Modal Helpers */
function openModal(id) {
  $(`#${id}`).classList.remove("hidden");
}
function closeModal(id) {
  $(`#${id}`).classList.add("hidden");
}

async function openSettingsModal() {
  const s = await api("/api/settings");
  $("#set-base-url").value = s.llm_base_url || "https://api.openai.com/v1";
  $("#set-api-key").value = s.llm_api_key_masked || "";
  $("#set-model").value = s.llm_model || "gpt-4.1";
  $("#set-sec-ua").value = s.sec_user_agent || "";
  $("#set-m-1a").value = s.llm_model_stage_1a || "";
  $("#set-m-1b").value = s.llm_model_stage_1b || "";
  $("#set-m-1c").value = s.llm_model_stage_1c || "";
  $("#set-m-1d").value = s.llm_model_stage_1d || "";
  $("#set-m-2").value = s.llm_model_stage_2 || "";
  $("#set-m-3").value = s.llm_model_stage_3 || "";
  $("#set-m-4").value = s.llm_model_stage_4 || "";
  $("#set-tavily-key").value = s.tavily_api_key_masked || "";
  openModal("modal-settings");
}

/* Event Bindings */
document.addEventListener("DOMContentLoaded", () => {
  init().catch((e) => showToast(`初始化失败：${e.message}`, 4000));

  $("#btn-new-run").addEventListener("click", () => openModal("modal-new-run"));
  $("#btn-empty-new").addEventListener("click", () => openModal("modal-new-run"));
  $("#btn-open-settings").addEventListener("click", openSettingsModal);
  $("#btn-empty-settings").addEventListener("click", openSettingsModal);

  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => closeModal(btn.dataset.close));
  });

  $("#btn-quick-mcd").addEventListener("click", () => {
    $("#new-company").value = "McDonald's";
    $("#new-ticker").value = "MCD";
  });
  $("#btn-quick-aapl").addEventListener("click", () => {
    $("#new-company").value = "Apple";
    $("#new-ticker").value = "AAPL";
  });
  $("#btn-quick-msft").addEventListener("click", () => {
    $("#new-company").value = "Microsoft";
    $("#new-ticker").value = "MSFT";
  });

  document.querySelectorAll("[data-preset-url]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#set-base-url").value = btn.dataset.presetUrl;
      $("#set-model").value = btn.dataset.presetModel;
    });
  });

  $("#form-new-run").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const payload = {
        company: $("#new-company").value.trim(),
        ticker: $("#new-ticker").value.trim().toUpperCase(),
        target_return_pct: parseFloat($("#new-target-return").value || "10"),
        margin_of_safety_pct: parseFloat($("#new-margin-safety").value || "30"),
      };
      const res = await api("/api/runs", { method: "POST", body: JSON.stringify(payload) });
      closeModal("modal-new-run");
      await loadRuns();
      await selectRun(res.run.run_id);
      showToast(`已创建 ${res.run.company} (${res.run.ticker})`);
    } catch (err) {
      showToast(`创建失败：${err.message}`, 4000);
    }
  });

  $("#form-settings").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const payload = {
        llm_base_url: $("#set-base-url").value.trim(),
        llm_api_key: $("#set-api-key").value.trim(),
        llm_model: $("#set-model").value.trim(),
        sec_user_agent: $("#set-sec-ua").value.trim(),
        llm_model_stage_1a: $("#set-m-1a").value.trim(),
        llm_model_stage_1b: $("#set-m-1b").value.trim(),
        llm_model_stage_1c: $("#set-m-1c").value.trim(),
        llm_model_stage_1d: $("#set-m-1d").value.trim(),
        llm_model_stage_2: $("#set-m-2").value.trim(),
        llm_model_stage_3: $("#set-m-3").value.trim(),
        llm_model_stage_4: $("#set-m-4").value.trim(),
        tavily_api_key: $("#set-tavily-key").value.trim(),
      };
      const updated = await api("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
      updateSettingsIndicator(updated);
      closeModal("modal-settings");
      showToast("模型与接口设置已保存");
    } catch (err) {
      showToast(`保存失败：${err.message}`, 4000);
    }
  });

  $("#btn-primary-action").addEventListener("click", async () => {
    const action = $("#btn-primary-action").dataset.action;
    if (action === "download_report") {
      window.open(
        `/api/runs/${encodeURIComponent(state.currentRunId)}/artifacts/04_report.md/download`,
        "_blank"
      );
      return;
    }
    if (action && action.startsWith("retry:")) {
      await startPipeline("single", action.slice(6));
      return;
    }
    if (action === "phase_3" && !$("#cp2-banner").classList.contains("hidden")) {
      await saveStage3Config();
    }
    await startPipeline(action);
  });

  $("#btn-cancel-run").addEventListener("click", async () => {
    await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/cancel`, { method: "POST" });
    showToast("已请求停止运行");
    await refreshCurrentRun();
  });

  $("#btn-refresh").addEventListener("click", async () => {
    await loadRuns();
    await refreshCurrentRun();
    showToast("状态已刷新");
  });

  $("#btn-cp1-edit").addEventListener("click", async () => {
    await loadArtifact("01_data.md");
    setViewMode("edit");
  });
  $("#btn-cp1-proceed").addEventListener("click", async () => {
    if (state.dirty) await saveCurrentArtifact();
    await startPipeline("phase_2");
  });

  $("#btn-cp2-edit").addEventListener("click", async () => {
    await loadArtifact("02_assumptions.md");
    setViewMode("edit");
  });
  $("#btn-fill-mcd-override").addEventListener("click", () => {
    $("#s3-overrides").value = state.meta.mcd_override_example || "";
  });
  $("#btn-save-s3-cfg").addEventListener("click", saveStage3Config);
  $("#btn-cp2-proceed").addEventListener("click", async () => {
    if (state.dirty) await saveCurrentArtifact();
    await saveStage3Config();
    await startPipeline("phase_3");
  });

  $("#btn-mode-preview").addEventListener("click", () => setViewMode("preview"));
  $("#btn-mode-edit").addEventListener("click", () => setViewMode("edit"));
  $("#btn-save-artifact").addEventListener("click", saveCurrentArtifact);

  $("#artifact-editor").addEventListener("input", () => {
    state.dirty = true;
    $("#unsaved-indicator").classList.remove("hidden");
  });

  $("#artifact-editor").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      saveCurrentArtifact();
    }
  });

  $("#btn-rerun-stage").addEventListener("click", async () => {
    const sid = ARTIFACT_TO_STAGE[state.currentArtifact];
    if (!sid) return;
    if (sid === "3" && !$("#cp2-banner").classList.contains("hidden")) {
      await saveStage3Config();
    }
    await startPipeline("single", sid);
  });

  $("#btn-download-artifact").addEventListener("click", () => {
    window.open(
      `/api/runs/${encodeURIComponent(state.currentRunId)}/artifacts/${encodeURIComponent(state.currentArtifact)}/download`,
      "_blank"
    );
  });

  $("#btn-run-model").addEventListener("click", async () => {
    try {
      if (state.dirty && state.currentArtifact === "03_model.py") {
        await saveCurrentArtifact();
      }
      showToast("正在运行 03_model.py...");
      const res = await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/run-model`, {
        method: "POST",
      });
      state.modelOutput = res.stdout + (res.stderr ? `\n--- STDERR ---\n${res.stderr}` : "");
      $("#model-output-pre").textContent = state.modelOutput || "(无输出)";
      $("#model-output-panel").classList.remove("hidden");
      showToast(`03_model.py 运行结束（exit=${res.exit_code}, ${res.elapsed_seconds}s）`);
    } catch (err) {
      showToast(`运行出错：${err.message}`, 4000);
    }
  });

  $("#btn-close-model-output").addEventListener("click", () => {
    $("#model-output-panel").classList.add("hidden");
  });

  $("#btn-clear-logs").addEventListener("click", () => {
    $("#log-stream").innerHTML = '<div class="log-empty">日志已清空。</div>';
  });
});
