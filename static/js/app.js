import {
  FRAMEWORK_META,
  stepToNode,
  renderFlowchart,
  computeStepProgress,
} from "./flows.js";
import { renderFinalReport, showReportTabHint } from "./report.js";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const state = {
  t0: 0,
  session: null,
  chosen: [],
  logs: [],
  comparison: null,
  benchmark: null,
  frozenTranscript: null,
  reportPaths: null,
  finalReport: null,
  wallTimer: null,
  whisperPct: 0,
  audioDurationSec: null,
  whisperHealth: null,
  whisperDeviceLabel: "local ASR",
  frameworks: {
    autogen: { status: "idle", activeNode: null, doneNodes: [], result: null, progress: 0 },
    langgraph: { status: "idle", activeNode: null, doneNodes: [], result: null, progress: 0 },
    crewai: { status: "idle", activeNode: null, doneNodes: [], result: null, progress: 0 },
  },
};

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function formatWallClock(ms) {
  const sec = Math.floor(ms / 1000);
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function elapsed() {
  if (!state.t0) return "+0s";
  return `+${formatWallClock(Date.now() - state.t0)}`;
}

function startWallTimer() {
  stopWallTimer();
  state.wallTimer = setInterval(() => {
    if (!state.running) return;
    const wall = formatWallClock(Date.now() - state.t0);
    let phase = "processing";
    const running = state.chosen.find((f) => state.frameworks[f].status === "running");
    if (running && state.whisperPct > 0 && state.whisperPct < 100) {
      const dev = state.whisperDeviceLabel || "local ASR";
      phase = `Whisper ${state.whisperPct}% on ${dev}`;
    } else if (running) {
      phase = `${FRAMEWORK_META[running].label} pipeline`;
    }
    $("#run-status").textContent = `Running ${wall} — ${phase}`;
  }, 1000);
}

function stopWallTimer() {
  if (state.wallTimer) {
    clearInterval(state.wallTimer);
    state.wallTimer = null;
  }
}

function setProgressBar(id, pct, labelHtml, indeterminate = false) {
  for (const suffix of ["-fill", "-tab-fill"]) {
    const fill = $(`#${id}${suffix}`);
    if (!fill) continue;
    fill.classList.toggle("indeterminate", indeterminate);
    fill.classList.toggle("ok", !indeterminate && pct >= 100);
    if (!indeterminate) fill.style.width = `${Math.max(pct, pct > 0 ? 4 : 0)}%`;
  }
  for (const suffix of ["-label", "-tab-label"]) {
    const lbl = $(`#${id}${suffix}`);
    if (lbl && labelHtml) lbl.innerHTML = labelHtml;
  }
}

function updateTabDot(fw, status) {
  const dot = $(`.tab[data-tab="${fw}"] .dot`);
  if (!dot) return;
  dot.className = "dot";
  if (status === "running") dot.classList.add("running");
  else if (status === "done") dot.classList.add("done");
  else if (status === "error") dot.classList.add("fail");
}

function renderFlow(fw) {
  const el = $(`#flow-${fw}`);
  if (el) el.innerHTML = renderFlowchart(fw, state.frameworks[fw]);
}

function addLog(fw, step, detail, cls = "") {
  state.logs.push({ fw, step, detail, cls, time: elapsed() });
  const html = `
    <div class="log-line ${cls}">
      <span class="log-time">${elapsed()}</span>
      <span class="log-fw ${fw}">${fw}</span>
      <span class="log-step">${escapeHtml(step)}</span>
      <span>${escapeHtml(detail)}</span>
    </div>`;
  ["log-all", `log-${fw}`].forEach((id) => {
    const el = $(`#${id}`);
    if (el) {
      el.insertAdjacentHTML("beforeend", html);
      el.scrollTop = el.scrollHeight;
    }
  });
}

function markFlowNode(fw, nodeId, phase) {
  const fs = state.frameworks[fw];
  if (phase === "active") fs.activeNode = nodeId;
  else if (phase === "done" && nodeId && !fs.doneNodes.includes(nodeId)) {
    fs.doneNodes.push(nodeId);
    fs.activeNode = null;
  }
  fs.progress = computeStepProgress(fw, fs.doneNodes);
  setProgressBar(
    `prog-${fw}`,
    fs.progress,
    `<strong>${FRAMEWORK_META[fw].label}</strong> ${fs.progress}%`,
    fs.status === "running" && fs.progress < 100,
  );
  renderFlow(fw);
}

function renderFrameworkTab(fw) {
  const fs = state.frameworks[fw];
  const statusEl = $(`#status-${fw}`);
  const resultsEl = $(`#results-${fw}`);
  const badges = { idle: "idle", running: "run", done: "ok", error: "bad" };
  if (statusEl) {
    statusEl.innerHTML = `<span class="status-badge ${badges[fs.status]}">${fs.status.toUpperCase()}</span>`;
  }
  if (!resultsEl) return;
  if (!fs.result) {
    resultsEl.innerHTML = `<div class="empty-state">Run a pipeline to see ${FRAMEWORK_META[fw].label} output.</div>`;
    return;
  }
  const r = fs.result;
  resultsEl.innerHTML = `
    <div class="metrics">
      <div class="metric"><strong>Time</strong><span>${r.elapsed_sec}s</span></div>
      <div class="metric"><strong>Fix attempts</strong><span>${r.fix_attempts}</span></div>
      <div class="metric"><strong>Errors</strong><span>${r.errors.length}</span></div>
      <div class="metric"><strong>Transcript</strong><span>${(r.transcript || "").length}c</span></div>
    </div>
    <h3>Transcript</h3><pre class="result-block">${escapeHtml(r.transcript || "(empty)")}</pre>
    <h3>Report JSON</h3><pre class="result-block">${escapeHtml(JSON.stringify(r.report_json, null, 2))}</pre>
    <h3>Trace</h3><pre class="result-block">${escapeHtml((r.trace || []).join("\n"))}</pre>`;
}

function renderOverview() {
  const grid = $("#overview-cards");
  if (!grid) return;
  const fws = ["autogen", "langgraph", "crewai"].filter(
    (fw) => state.chosen.includes(fw) || state.frameworks[fw].status !== "idle",
  );
  grid.innerHTML = fws.map((fw) => {
    const fs = state.frameworks[fw];
    const meta = FRAMEWORK_META[fw];
    const badge = fs.status === "done" ? "ok" : fs.status === "error" ? "bad" : fs.status === "running" ? "run" : "idle";
    return `
      <div class="card fw-card ${fw}">
        <div class="framework-header"><h2>${meta.label}</h2><span class="status-badge ${badge}">${fs.status}</span></div>
        <p style="font-size:0.82rem;color:var(--muted);margin-bottom:0.75rem">${meta.desc}</p>
        <div class="progress-track"><div class="progress-fill ${fs.progress >= 100 ? "ok" : ""}" style="width:${fs.progress}%"></div></div>
        <button type="button" class="btn btn-ghost" style="margin-top:0.75rem;font-size:0.8rem" data-goto="${fw}">Open tab →</button>
      </div>`;
  }).join("");
  grid.querySelectorAll("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.goto));
  });
}

function switchTab(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${name}`));
}

function showReportReadyBanner(report) {
  const banner = $("#report-ready-banner");
  if (!banner || !report) return;
  const w = report.benchmark?.wer;
  const txt = w
    ? `WER ${(w.wer * 100).toFixed(1)}% vs gold · open Report for full tables.`
    : "Comparison tables, ASR benchmark, and clinical side-by-side.";
  const el = $("#report-banner-text");
  if (el) el.textContent = txt;
  banner.classList.remove("hidden");
}

function refreshFinalReportUI() {
  renderFinalReport(state.finalReport, $("#final-report-root"));
}

function handleEvent(ev) {
  if (ev.type === "gold_status") {
    addLog("system", "gold", ev.gold?.message || "gold lookup");
    return;
  }
  if (ev.type === "transcript_frozen") {
    state.frozenTranscript = ev;
    setProgressBar("prog-whisper", 100, `<strong>Whisper</strong> frozen ${ev.chars}c (${ev.model}, ${ev.source})`, false);
    addLog("system", "whisper", `Frozen ${ev.chars} chars · ${ev.elapsed_sec}s · ${ev.path}`, "done-line");
    return;
  }
  if (ev.type === "final_report") {
    state.finalReport = ev.report;
    if (state.benchmark?.wer && state.finalReport?.asr) {
      state.finalReport.asr.wer = state.benchmark.wer;
    }
    refreshFinalReportUI();
    showReportReadyBanner(state.finalReport);
    return;
  }
  if (ev.type === "report_saved") {
    state.reportPaths = ev.paths;
    addLog("system", "report", `Saved → ${ev.paths?.final_report_md || "final_report.md"}`, "done-line");
    return;
  }
  if (ev.type === "benchmark") {
    state.benchmark = ev.benchmark;
    if (state.finalReport?.asr && ev.benchmark?.wer) {
      state.finalReport.asr.wer = ev.benchmark.wer;
      refreshFinalReportUI();
    }
    const w = ev.benchmark?.wer;
    if (w) addLog("system", "benchmark", `WER ${(w.wer * 100).toFixed(1)}%`);
    else if (ev.benchmark?.candidate_written) addLog("system", "benchmark", "Gold candidate written — please review once");
    return;
  }
  if (ev.type === "session") {
    state.audioDurationSec = ev.audio_duration_sec || null;
    if (ev.whisper_device_label) state.whisperDeviceLabel = ev.whisper_device_label;
    const est = ev.whisper_estimate_min;
    const devLbl = ev.whisper_device_label || state.whisperDeviceLabel;
    const estTxt = est ? ` · Whisper est. ${est[0]}–${est[1]} min on ${devLbl}` : "";
    addLog("system", "session", `id=${ev.session} · model=${ev.whisper_model || "?"} · ${ev.frameworks.join(", ")}${estTxt}`);
    return;
  }
  if (ev.type === "framework_start") {
    const fw = ev.framework;
    Object.assign(state.frameworks[fw], { status: "running", doneNodes: [], activeNode: "start", result: null, progress: 0 });
    updateTabDot(fw, "running");
    markFlowNode(fw, "start", "active");
    addLog(fw, "▶ start", `Pipeline ${ev.index}/${ev.total}`);
    renderFrameworkTab(fw);
    renderOverview();
    return;
  }
  if (ev.type === "progress") {
    const fw = ev.framework || "system";
    if (ev.progress_pct != null) {
      state.whisperPct = ev.progress_pct;
      if (ev.whisper_device_label) state.whisperDeviceLabel = ev.whisper_device_label;
      const dev = ev.whisper_device_label || state.whisperDeviceLabel;
      setProgressBar(
        "prog-whisper",
        ev.progress_pct,
        `<strong>Whisper</strong> ${ev.progress_pct}% · ${dev}`,
        ev.progress_pct > 0 && ev.progress_pct < 100,
      );
    }
    const node = ev.flow_node || stepToNode(ev.step, fw);
    if (fw !== "system" && node) {
      const fs = state.frameworks[fw];
      if (fs.activeNode && fs.activeNode !== node) markFlowNode(fw, fs.activeNode, "done");
      markFlowNode(fw, node, "active");
    }
    addLog(fw, ev.step, ev.detail);
    return;
  }
  if (ev.type === "framework_done") {
    const fw = ev.framework;
    const r = ev.result;
    const fs = state.frameworks[fw];
    fs.status = r.success ? "done" : "error";
    fs.result = r;
    fs.activeNode = null;
    fs.progress = 100;
    (FRAMEWORK_META[fw]?.nodes || []).forEach((n) => {
      if (!fs.doneNodes.includes(n.id)) fs.doneNodes.push(n.id);
    });
    updateTabDot(fw, r.success ? "done" : "error");
    setProgressBar(`prog-${fw}`, 100, `<strong>${FRAMEWORK_META[fw].label}</strong> done`, false);
    renderFlow(fw);
    renderFrameworkTab(fw);
    addLog(fw, r.success ? "✓ done" : "✗ fail", `${r.elapsed_sec}s · ${r.errors.length} errors`, r.success ? "done-line" : "error");
    const doneCount = state.chosen.filter((f) => ["done", "error"].includes(state.frameworks[f].status)).length;
    setProgressBar("prog-global", Math.round((doneCount / state.chosen.length) * 100), `<strong>Overall</strong> ${doneCount}/${state.chosen.length}`);
    renderOverview();
    return;
  }
  if (ev.type === "error") addLog("system", "error", ev.detail, "error");
}

const WHISPER_CPU_FACTORS = {
  tiny: [0.12, 0.28],
  base: [0.22, 0.5],
  small: [0.35, 0.75],
  medium: [0.65, 1.4],
  "large-v2": [0.85, 1.9],
  "large-v3": [0.85, 1.9],
  large: [0.85, 1.9],
};
const WHISPER_GPU_FACTORS = {
  tiny: [0.01, 0.03],
  base: [0.02, 0.05],
  small: [0.03, 0.08],
  medium: [0.05, 0.12],
  "large-v2": [0.08, 0.18],
  "large-v3": [0.08, 0.18],
  large: [0.08, 0.18],
};

function estimateWhisperMin(audioSec, model, device) {
  const table = device === "cuda" ? WHISPER_GPU_FACTORS : WHISPER_CPU_FACTORS;
  const [loF, hiF] = table[model] || (device === "cuda" ? [0.05, 0.15] : [0.3, 0.7]);
  return [Math.max(1, Math.floor((audioSec * loF) / 60)), Math.max(2, Math.ceil((audioSec * hiF) / 60))];
}

function populateWhisperModels(h) {
  const sel = $("#whisper-model");
  if (!sel) return;
  const options = h.whisper_model_options || [];
  const prev = sel.value;
  sel.innerHTML = options
    .map((o) => {
      const tag = o.tag ? ` · ${o.tag}` : "";
      return `<option value="${escapeHtml(o.id)}">${escapeHtml(o.label)}${tag}</option>`;
    })
    .join("");
  const def = h.whisper_default_model || "large-v2";
  if (prev && options.some((o) => o.id === prev)) sel.value = prev;
  else sel.value = def;
  updateWhisperModelHint();
}

function updateWhisperModelHint() {
  const h = state.whisperHealth;
  const sel = $("#whisper-model");
  const hint = $("#whisper-model-hint");
  if (!h || !sel || !hint) return;
  const opt = (h.whisper_model_options || []).find((o) => o.id === sel.value);
  const desc = opt?.description || "";
  hint.textContent = `${desc} · compute ${h.whisper_compute_type} · ${h.whisper_device_note || ""}`;
}

function updateWhisperTimeEstimate(audioSec) {
  const el = $("#whisper-time-estimate");
  const h = state.whisperHealth;
  const sel = $("#whisper-model");
  if (!el || !h || !sel) return;
  if (!audioSec || audioSec <= 0) {
    el.textContent = "";
    return;
  }
  const model = sel.value;
  const device = h.whisper_device || "cpu";
  const [lo, hi] = estimateWhisperMin(audioSec, model, device);
  const dur = formatWallClock(audioSec * 1000);
  el.textContent = `Selected file ≈ ${dur} audio → est. ${lo}–${hi} min on ${h.whisper_device_label} (${model})`;
}

function applyWhisperHealth(h) {
  state.whisperHealth = h;
  state.whisperDeviceLabel = h.whisper_device_label || h.whisper_device || "local ASR";
  const badge = $("#asr-device-badge");
  if (badge) {
    const gpu = h.whisper_gpu_available;
    badge.className = `badge-pill ${gpu ? "gpu ok" : "cpu"}`;
    badge.textContent = gpu
      ? `GPU · ${h.whisper_device_label}`
      : h.whisper_device_label || h.whisper_device;
  }
  populateWhisperModels(h);
  const progLbl = $("#prog-whisper-label");
  if (progLbl) {
    progLbl.innerHTML = `<strong>Whisper</strong> (${h.whisper_device_label || "local"})`;
  }
}

async function loadHealth() {
  const h = await fetch("/api/health").then((r) => r.json());
  applyWhisperHealth(h);
  $("#health-badges").innerHTML = `
    <span class="badge-pill ${h.openai_key_set ? "ok" : "warn"}">OpenAI ${h.openai_key_set ? "✓" : "✗"}</span>
    <span class="badge-pill ${h.whisper_gpu_available ? "gpu ok" : ""}">ASR ${escapeHtml(h.whisper_device_label || h.whisper_device)}</span>
    <span class="badge-pill ${h.ffmpeg ? "ok" : ""}">ffmpeg ${h.ffmpeg ? "✓" : "—"}</span>
    <span class="badge-pill ok">Loguru</span>`;
  if (!h.openai_key_set) {
    $("#submit").disabled = true;
    $("#run-status").textContent = "Set OPENAI_API_KEY in webapp/.env";
  } else {
    $("#run-status").textContent = `Ready · ${h.whisper_device_label} · logs → ${h.log_file}`;
  }
  const grafanaUrl = h.grafana_url || "http://localhost:3000";
  $("#grafana-link").href = grafanaUrl;
  $("#grafana-dash").href = `${grafanaUrl}/d/clinical-pipeline/greek-clinical-pipeline`;
}

async function refreshFileLogs() {
  try {
    const data = await fetch("/api/logs?lines=150").then((r) => r.json());
    const el = $("#log-file");
    if (!el) return;
    el.innerHTML = data.lines.map((line) =>
      `<div class="log-line"><span></span><span class="log-fw system">file</span><span></span><span>${escapeHtml(line)}</span></div>`,
    ).join("");
    el.scrollTop = el.scrollHeight;
  } catch (_) { /* optional */ }
}

async function runPipelines() {
  const file = $("#audio").files[0];
  if (!file) return;
  const fws = [...$$('input[name="fw"]:checked')].map((c) => c.value);
  if (!fws.length) return alert("Select at least one framework.");

  state.chosen = fws;
  state.t0 = Date.now();
  state.running = true;
  state.whisperPct = 0;
  state.comparison = null;
  state.benchmark = null;
  state.frozenTranscript = null;
  state.reportPaths = null;
  state.finalReport = null;
  $$(".log-panel").forEach((el) => (el.innerHTML = ""));
  $("#report-ready-banner")?.classList.add("hidden");
  refreshFinalReportUI();
  $("#submit").disabled = true;
  $("#run-status").textContent = `Running ${fws.length} pipeline(s)…`;
  setProgressBar("prog-global", 0, "<strong>Overall</strong> starting…", true);
  setProgressBar("prog-whisper", 0, "<strong>Whisper</strong> waiting…", false);
  startWallTimer();

  ["autogen", "langgraph", "crewai"].forEach((fw) => {
    state.frameworks[fw] = { status: "idle", activeNode: null, doneNodes: [], result: null, progress: 0 };
    updateTabDot(fw, "idle");
    setProgressBar(`prog-${fw}`, 0, `<strong>${FRAMEWORK_META[fw].label}</strong> waiting…`, false);
    renderFlow(fw);
    renderFrameworkTab(fw);
  });

  const fd = new FormData();
  fd.append("file", file);
  fd.append("frameworks", fws.join(","));
  fd.append("whisper_model", $("#whisper-model")?.value || "large-v2");

  try {
    const res = await fetch("/api/process/stream", { method: "POST", body: fd });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        handleEvent(ev);
        if (ev.type === "complete") {
          state.comparison = ev.comparison;
          state.session = ev.session;
          if (ev.report_paths) state.reportPaths = ev.report_paths;
          if (ev.final_report) {
            state.finalReport = ev.final_report;
            if (state.benchmark?.wer && state.finalReport.asr) {
              state.finalReport.asr.wer = state.benchmark.wer;
            }
            refreshFinalReportUI();
            showReportReadyBanner(state.finalReport);
            showReportTabHint();
            switchTab("report");
            $("#panel-report")?.scrollIntoView({ behavior: "smooth", block: "start" });
          }
          renderOverview();
        }
      }
    }
    $("#run-status").textContent = state.finalReport
      ? "Done — open Report tab for comparison tables."
      : state.reportPaths
        ? "Done — report saved locally."
        : "Done.";
    setProgressBar("prog-global", 100, "<strong>Overall</strong> complete", false);
    await refreshFileLogs();
  } catch (err) {
    $("#run-status").textContent = "Error: " + err.message;
    addLog("system", "error", err.message, "error");
  } finally {
    state.running = false;
    stopWallTimer();
    $("#submit").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $$(".tab").forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));
  const zone = $("#upload-zone");
  const input = $("#audio");
  zone.addEventListener("click", () => input.click());
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      $("#file-name").textContent = e.dataTransfer.files[0].name;
    }
  });
  input.addEventListener("change", async () => {
    const file = input.files[0];
    $("#file-name").textContent = file?.name || "No file selected";
    if (!file) {
      updateWhisperTimeEstimate(null);
      return;
    }
    try {
      const url = URL.createObjectURL(file);
      const audio = new Audio(url);
      await new Promise((resolve, reject) => {
        audio.addEventListener("loadedmetadata", resolve, { once: true });
        audio.addEventListener("error", reject, { once: true });
      });
      URL.revokeObjectURL(url);
      if (Number.isFinite(audio.duration) && audio.duration > 0) {
        updateWhisperTimeEstimate(audio.duration);
      }
    } catch {
      updateWhisperTimeEstimate(null);
    }
  });
  $("#whisper-model")?.addEventListener("change", () => {
    updateWhisperModelHint();
    const file = input.files[0];
    if (file) input.dispatchEvent(new Event("change"));
  });
  ["autogen", "langgraph", "crewai"].forEach((fw) => { renderFlow(fw); renderFrameworkTab(fw); });
  refreshFinalReportUI();
  $("#goto-report-btn")?.addEventListener("click", () => switchTab("report"));
  loadHealth();
  refreshFileLogs();
  setInterval(refreshFileLogs, 8000);
  $("#form").addEventListener("submit", (e) => { e.preventDefault(); runPipelines(); });
});
