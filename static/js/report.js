/** Final report tab — comparison tables, ASR benchmark, clinical side-by-side. */

const FW_CLASS = { autogen: "autogen", langgraph: "langgraph", crewai: "crewai" };

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pct(v) {
  if (v == null || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

function fmtSec(v) {
  if (v == null) return "—";
  const n = Number(v);
  if (n >= 60) return `${Math.floor(n / 60)}m ${Math.round(n % 60)}s`;
  return `${n.toFixed(2)}s`;
}

function winnerBadge(fw, label) {
  return `<span class="winner-pill ${FW_CLASS[fw] || ""}">${esc(label || fw)}</span>`;
}

function statusCell(ok) {
  const cls = ok ? "ok" : "bad";
  return `<span class="status-badge ${cls}">${ok ? "OK" : "FAIL"}</span>`;
}

function isWinner(winners, metric, fw) {
  return winners && winners[metric] === fw;
}

function thClass(fw, winners, metric) {
  if (isWinner(winners, metric, fw)) return "col-winner";
  return FW_CLASS[fw] || "";
}

function renderTimingBar(timing) {
  if (!timing) return "";
  const total = Math.max(timing.total_sec || timing.session_wall_sec || 1, 0.01);
  const whisper = timing.whisper_sec || 0;
  const orch = timing.orchestration_sec || 0;
  const overhead = timing.overhead_sec || 0;
  const cached = Boolean(timing.asr_cached);
  const original = timing.whisper_original_sec;

  let segments = "";
  if (cached) {
    const oPct = Math.max(4, Math.round((orch / total) * 100));
    const hPct = Math.max(0, 100 - oPct - (whisper > 0.5 ? 4 : 0));
    const wPct = whisper > 0.5 ? Math.max(4, 100 - oPct - hPct) : 0;
    if (wPct > 0) {
      segments += `<div class="timing-seg whisper" style="width:${wPct}%">ASR load</div>`;
    }
    segments += `<div class="timing-seg orch" style="width:${oPct}%">Agents ${oPct}%</div>`;
    if (hPct > 2) {
      segments += `<div class="timing-seg overhead" style="width:${hPct}%">other</div>`;
    }
  } else {
    const wPct = Math.round((whisper / total) * 100);
    const oPct = Math.max(4, Math.round((orch / total) * 100));
    const hPct = Math.max(0, 100 - wPct - oPct);
    segments = `
      <div class="timing-seg whisper" style="width:${Math.max(wPct, whisper > 0 ? 4 : 0)}%">Whisper ${wPct}%</div>
      <div class="timing-seg orch" style="width:${oPct}%">Agents ${oPct}%</div>
      ${hPct > 2 ? `<div class="timing-seg overhead" style="width:${hPct}%">other</div>` : ""}`;
  }

  const cacheNote = cached
    ? `<p class="timing-cache-note">ASR cached (<code>${esc(timing.asr_source || "cache")}</code>) — original Whisper ${fmtSec(original)} not re-run this session.</p>`
    : "";

  const legendWhisper = cached
    ? `<span><i class="dot-swatch whisper"></i> ASR this session ${fmtSec(whisper)}</span>
       <span><i class="dot-swatch cached"></i> ASR original ${fmtSec(original)}</span>`
    : `<span><i class="dot-swatch whisper"></i> ASR ${fmtSec(whisper)}</span>`;

  return `
    ${cacheNote}
    <div class="timing-bar" title="${cached ? "This session" : "Full pipeline"} — ${fmtSec(total)}">
      ${segments}
    </div>
    <div class="timing-legend">
      ${legendWhisper}
      <span><i class="dot-swatch orch"></i> Orchestration ${fmtSec(orch)}</span>
      <span><i class="dot-swatch total"></i> Session wall ${fmtSec(timing.session_wall_sec ?? total)}</span>
    </div>`;
}

function renderSessionMeta(report) {
  const timing = report.timing || {};
  const wall = report.session_wall_sec ?? report.wall_elapsed_sec;
  const parts = [];
  if (report.generated_at) parts.push(esc(report.generated_at));
  if (wall != null) parts.push(`session wall ${fmtSec(wall)}`);
  if (timing.asr_cached && timing.whisper_original_sec) {
    parts.push(`ASR cached · original ${fmtSec(timing.whisper_original_sec)}`);
  }
  return parts.join(" · ");
}

function renderTranscriptTimingRow(asr, timing) {
  const chars = asr.chars?.toLocaleString() || "—";
  const source = esc(asr.source || timing?.asr_source || "");
  if (asr.cached || timing?.asr_cached) {
    const orig = asr.elapsed_original_sec ?? timing?.whisper_original_sec;
    const load = asr.elapsed_sec ?? timing?.whisper_sec ?? 0;
    return `${chars} chars · <strong>${source}</strong> · loaded in ${fmtSec(load)} · original ASR ${fmtSec(orig)}`;
  }
  return `${chars} chars · ${source} · ${fmtSec(asr.elapsed_sec)}`;
}

function renderAsrSection(report) {
  const asr = report.asr || {};
  const wer = asr.wer || report.benchmark?.wer;
  const gold = report.gold || {};
  const ent = report.benchmark?.entity_f1;
  const bestEnt = report.benchmark?.best_entity_f1_framework;

  let werRow = `<tr><td>WER vs gold</td><td colspan="3" class="muted">No human-reviewed reference</td></tr>`;
  if (wer) {
    werRow = `
      <tr class="highlight-row">
        <td>WER vs gold</td>
        <td colspan="3"><strong class="metric-big">${pct(wer.wer)}</strong>
          <span class="muted"> · ${wer.errors} errors / ${wer.ref_words} ref words</span></td>
      </tr>`;
  }

  let entRow = "";
  if (ent && ent.f1 != null) {
    entRow = `
      <tr>
        <td>Entity F1 (best pipeline)</td>
        <td colspan="3">${pct(ent.f1)} · P=${pct(ent.precision)} R=${pct(ent.recall)}
          ${bestEnt ? ` · best: ${winnerBadge(bestEnt.framework, bestEnt.framework)}` : ""}</td>
      </tr>`;
  }

  return `
    <section class="report-section">
      <h3>ASR &amp; gold benchmark</h3>
      <p class="report-lead">One shared Whisper run — all frameworks read the same frozen transcript.</p>
      <table class="report-table report-table-meta">
        <tbody>
          <tr><td>Whisper model</td><td colspan="3"><code>${esc(report.whisper_model)}</code></td></tr>
          <tr><td>Transcript</td><td colspan="3">${renderTranscriptTimingRow(asr, report.timing)}</td></tr>
          <tr><td>Gold clip</td><td colspan="3"><code>${esc(gold.clip_id || "—")}</code> · ${gold.human_reviewed ? "human reviewed" : "draft / missing"}</td></tr>
          ${werRow}
          ${entRow}
        </tbody>
      </table>
    </section>`;
}

function renderComparisonTable(report) {
  const rows = report.framework_rows || [];
  const winners = (report.comparison || {}).winners || {};
  if (!rows.length) {
    return `<p class="empty-state">Run all three frameworks to see comparison.</p>`;
  }

  const header = rows
    .map(
      (r) =>
        `<th class="${thClass(r.framework, winners, "speed")} ${FW_CLASS[r.framework] || ""}">${esc(r.label)}</th>`,
    )
    .join("");

  function rowCells(fn) {
    return rows.map((r) => `<td class="${FW_CLASS[r.framework] || ""}">${fn(r)}</td>`).join("");
  }

  const metrics = [
    {
      label: "Status",
      cells: (r) => statusCell(r.success),
      winner: "reliability",
    },
    {
      label: "Time (orchestration)",
      cells: (r) => {
        const w = isWinner(winners, "speed", r.framework);
        return w ? `<strong class="winner-val">${fmtSec(r.elapsed_sec)}</strong>` : fmtSec(r.elapsed_sec);
      },
      winner: "speed",
    },
    {
      label: "Validation errors",
      cells: (r) => String(r.errors_count),
      winner: "reliability",
    },
    {
      label: "Fix / retry attempts",
      cells: (r) => {
        const w = isWinner(winners, "adaptability", r.framework);
        const v = String(r.fix_attempts);
        return w ? `<strong class="winner-val">${v}</strong>` : v;
      },
      winner: "adaptability",
    },
    {
      label: "Symptoms extracted",
      cells: (r) => String(r.symptoms_count),
    },
    {
      label: "Entity F1 vs gold",
      cells: (r) => {
        const e = r.entity_f1;
        if (!e || e.f1 == null) return "—";
        return pct(e.f1);
      },
    },
    {
      label: "Evidence linked",
      cells: (r) => `${r.evidence_matched ?? 0}/${r.evidence_total ?? 0}`,
      winner: "extraction_quality",
    },
    {
      label: "Supervisor review",
      cells: (r) =>
        r.requires_supervisor_review
          ? '<span class="warn-val">REQUIRED</span>'
          : '<span class="muted">no</span>',
    },
    {
      label: "Safety check",
      cells: (r) =>
        r.safety_pass
          ? '<span class="status-badge ok">PASS</span>'
          : '<span class="status-badge bad">FAIL</span>',
    },
    {
      label: "Medications (count)",
      cells: (r) => {
        const n = r.medications_count || 0;
        return n > 0 ? `<span class="warn-val">${n}</span>` : "0";
      },
    },
  ];

  const body = metrics
    .map((m) => {
      const winFw = winners[m.winner];
      const label =
        winFw && m.winner
          ? `${m.label} <span class="muted">(${m.winner})</span>`
          : m.label;
      return `<tr><th>${label}</th>${rowCells(m.cells)}</tr>`;
    })
    .join("");

  const winnerRow = `
    <tr class="winners-row">
      <th>Winners</th>
      ${rows
        .map((r) => {
          const badges = [];
          if (winners.reliability === r.framework) badges.push("reliability");
          if (winners.speed === r.framework) badges.push("speed");
          if (winners.adaptability === r.framework) badges.push("adaptability");
          if (winners.extraction_quality === r.framework) badges.push("extraction");
          const txt = badges.length ? badges.join(", ") : "—";
          return `<td class="${FW_CLASS[r.framework] || ""}">${esc(txt)}</td>`;
        })
        .join("")}
    </tr>`;

  return `
    <section class="report-section">
      <h3>Framework comparison</h3>
      <div class="table-scroll">
        <table class="report-table report-table-compare">
          <thead><tr><th>Metric</th>${header}</tr></thead>
          <tbody>${body}${winnerRow}</tbody>
        </table>
      </div>
      <p class="report-footnote">${esc((report.comparison || {}).speed_note || "")} · ${esc((report.comparison || {}).reliability_note || "")}</p>
      ${renderFrameworkNotes(report.framework_rows)}
    </section>`;
}

function renderFrameworkNotes(rows) {
  if (!rows?.length) return "";
  const items = rows
    .filter((r) => r.note)
    .map((r) => `<li><strong>${esc(r.label)}</strong> — ${esc(r.note)}</li>`)
    .join("");
  if (!items) return "";
  return `<ul class="framework-notes">${items}</ul>`;
}

function renderRiskTable(report) {
  const rows = report.framework_rows || [];
  if (!rows.length) return "";

  const header = rows.map((r) => `<th class="${FW_CLASS[r.framework] || ""}">${esc(r.label)}</th>`).join("");

  function riskCell(r) {
    const risk = r.risk || {};
    const ideation = risk.ideation || "none";
    const cls = ideation === "active" ? "warn-val" : ideation === "passive" ? "" : "muted";
    return `
      <div><strong class="${cls}">Ideation:</strong> ${esc(ideation)}</div>
      <div class="muted" style="font-size:0.78rem;margin-top:0.35rem">
        plan=${risk.plan ? "yes" : "no"} · intent=${risk.intent ? "yes" : "no"} · means=${risk.means ? "yes" : "no"}
      </div>
      ${risk.protective_factors?.length ? `<div style="font-size:0.78rem;margin-top:0.35rem">Protective: ${esc(risk.protective_factors.join(", "))}</div>` : ""}
      ${r.requires_supervisor_review ? '<div class="warn-val" style="margin-top:0.35rem">⚠ Supervisor review required</div>' : ""}`;
  }

  return `
    <section class="report-section">
      <h3>Risk assessment (rule-based)</h3>
      <p class="report-lead">C-SSRS-style simplified flags — escalation is rule-based, not LLM opinion. Draft only; no auto-dial.</p>
      <div class="table-scroll">
        <table class="report-table report-table-clinical">
          <thead><tr><th>Field</th>${header}</tr></thead>
          <tbody>
            <tr><th>Risk profile</th>${rows.map((r) => `<td>${riskCell(r)}</td>`).join("")}</tr>
          </tbody>
        </table>
      </div>
    </section>`;
}

function renderEvidenceTable(report) {
  const rows = report.framework_rows || [];
  if (!rows.length) return "";

  const header = rows.map((r) => `<th class="${FW_CLASS[r.framework] || ""}">${esc(r.label)}</th>`).join("");

  return `
    <section class="report-section">
      <h3>Symptom evidence spans</h3>
      <p class="report-lead">Each symptom linked to a transcript quote for counselor verification in ~10 seconds.</p>
      <div class="table-scroll">
        <table class="report-table report-table-clinical">
          <thead><tr><th>Framework</th><th>Symptom → quote</th></tr></thead>
          <tbody>
            ${rows
              .map((r) => {
                const spans = r.symptom_evidence || [];
                if (!spans.length) return `<tr><th>${esc(r.label)}</th><td class="muted">—</td></tr>`;
                const items = spans
                  .map((e) => {
                    const q = e.quote ? `“${esc(e.quote)}”` : "<em>no match</em>";
                    return `<li><strong>${esc(e.symptom)}</strong> → ${q}</li>`;
                  })
                  .join("");
                return `<tr><th>${esc(r.label)}</th><td><ul class="symptom-list">${items}</ul></td></tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>
    </section>`;
}

function renderClinicalTable(report) {
  const rows = report.framework_rows || [];
  if (!rows.length) return "";

  const header = rows.map((r) => `<th class="${FW_CLASS[r.framework] || ""}">${esc(r.label)}</th>`).join("");

  function listCell(items) {
    if (!items || !items.length) return `<span class="muted">—</span>`;
    return `<ul class="symptom-list">${items.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`;
  }

  return `
    <section class="report-section">
      <h3>Clinical extraction (side-by-side)</h3>
      <div class="table-scroll">
        <table class="report-table report-table-clinical">
          <thead><tr><th>Field</th>${header}</tr></thead>
          <tbody>
            <tr>
              <th>Symptoms</th>
              ${rows.map((r) => `<td>${listCell(r.symptoms)}</td>`).join("")}
            </tr>
            <tr>
              <th>Diagnoses</th>
              ${rows.map((r) => `<td>${listCell(r.diagnoses)}</td>`).join("")}
            </tr>
            <tr>
              <th>Notes preview</th>
              ${rows.map((r) => `<td class="notes-cell">${esc(r.notes_preview || "—")}</td>`).join("")}
            </tr>
          </tbody>
        </table>
      </div>
    </section>`;
}

function renderRecommendations(report) {
  const recs = report.recommendations || [];
  if (!recs.length) return "";
  return `
    <section class="report-section">
      <h3>Recommendations</h3>
      <div class="rec-grid">
        ${recs
          .map(
            (r) => `
          <div class="rec-card ${FW_CLASS[r.tag] || r.tag || ""}">
            <strong>${esc(r.title)}</strong>
            <p>${esc(r.body)}</p>
          </div>`,
          )
          .join("")}
      </div>
    </section>`;
}

function renderDownloads(report) {
  const sid = report.session_id;
  const paths = report.report_paths || {};
  if (!sid) return "";
  return `
    <section class="report-section report-downloads">
      <h3>Export</h3>
      <div class="btn-row">
        <a class="btn btn-primary" href="/api/sessions/${esc(sid)}/report?format=md" download="final_report_${esc(sid)}.md">Download Markdown</a>
        <a class="btn btn-ghost" href="/api/sessions/${esc(sid)}/report" download="final_report_${esc(sid)}.json">Download JSON</a>
      </div>
      ${
        paths.final_report_md
          ? `<p class="report-footnote mono-path">Also on disk: <code>${esc(paths.final_report_md)}</code></p>`
          : ""
      }
    </section>`;
}

export function renderFinalReport(report, container) {
  if (!container) return;
  if (!report || !report.session_id) {
    container.innerHTML = `
      <div class="card report-empty">
        <h2>Final report</h2>
        <p class="empty-state">Run a pipeline on Overview — your comparison tables and ASR benchmark appear here when the run completes.</p>
      </div>`;
    return;
  }

  const winners = (report.comparison || {}).winners || {};
  const winnerChips = [
    winners.speed && `Speed: ${winners.speed}`,
    winners.reliability && `Reliability: ${winners.reliability}`,
    winners.extraction_quality && `Extraction: ${winners.extraction_quality}`,
    winners.adaptability && `Adaptability: ${winners.adaptability}`,
  ]
    .filter(Boolean)
    .map((w) => `<span class="winner-chip">${esc(w)}</span>`)
    .join("");

  container.innerHTML = `
    <div class="card report-hero">
      <div class="report-hero-top">
        <div>
          <p class="report-kicker">Final report · session <code>${esc(report.session_id)}</code></p>
          <h2>${esc(report.filename || "Audio run")}</h2>
          <p class="report-meta">${renderSessionMeta(report)}</p>
        </div>
        <div class="winner-chips">${winnerChips}</div>
      </div>
      <blockquote class="report-takeaway">${esc(report.takeaway || "")}</blockquote>
      ${renderTimingBar(report.timing)}
    </div>
    <div class="card report-disclaimer">
      <p><strong>DRAFT CHART — HUMAN REVIEW ONLY</strong> · No auto-dial · No auto-alert · Verify against source audio before any clinical use.</p>
    </div>
    <div class="card">${renderAsrSection(report)}</div>
    <div class="card">${renderComparisonTable(report)}</div>
    <div class="card">${renderRiskTable(report)}</div>
    <div class="card">${renderEvidenceTable(report)}</div>
    <div class="card">${renderClinicalTable(report)}</div>
    <div class="card">${renderRecommendations(report)}</div>
    <div class="card">${renderDownloads(report)}</div>`;
}

export function showReportTabHint() {
  const tab = document.querySelector('.tab[data-tab="report"]');
  if (tab) {
    tab.classList.add("has-report");
    const dot = tab.querySelector(".dot");
    if (dot) dot.classList.add("done");
  }
}
