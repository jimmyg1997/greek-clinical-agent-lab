"""Persist final run reports and session logs to disk (not only in the web UI)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPORTS_ROOT = Path(__file__).resolve().parent / "reports"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _framework_md(result: dict[str, Any]) -> str:
    fw = result.get("framework", "unknown")
    lines = [
        f"# {fw.upper()} — Clinical Report",
        "",
        f"- **Success:** {result.get('success')}",
        f"- **Elapsed:** {result.get('elapsed_sec')}s",
        f"- **Fix attempts:** {result.get('fix_attempts', 0)}",
        f"- **Errors:** {len(result.get('errors') or [])}",
        "",
    ]
    if result.get("errors"):
        lines.extend(["## Errors", ""])
        lines.extend(f"- {e}" for e in result["errors"])
        lines.append("")

    transcript = result.get("transcript") or ""
    lines.extend(["## Transcript", "", transcript, ""])

    markdown = result.get("markdown") or ""
    if markdown:
        lines.extend(["## Formatted report", "", markdown, ""])

    trace = result.get("trace") or []
    if trace:
        lines.extend(["## Trace", ""])
        lines.extend(f"- {t}" for t in trace)
        lines.append("")

    return "\n".join(lines)


def _summary_md(
    *,
    session_id: str,
    filename: str,
    whisper_model: str,
    results: list[dict[str, Any]],
    comparison: dict[str, Any],
    benchmark: dict[str, Any] | None,
    gold_info: dict[str, Any] | None,
    frozen: dict[str, Any] | None,
    ui_report: dict[str, Any] | None = None,
) -> str:
    lines = [
        "# Greek Clinical Pipeline — Final Report",
        "",
        f"- **Session:** `{session_id}`",
        f"- **File:** {filename}",
        f"- **Whisper model:** {whisper_model}",
        f"- **Generated:** {_utc_now()}",
        "",
    ]

    timing = (ui_report or {}).get("timing") or {}
    if timing.get("session_wall_sec") is not None:
        lines.append(f"- **Session wall:** {timing['session_wall_sec']}s")
    if ui_report and ui_report.get("takeaway"):
        lines.extend(["", ui_report["takeaway"], ""])

    if frozen:
        lines.extend([
            "## Frozen transcript (shared ASR)",
            "",
            f"- Chars: {frozen.get('chars', len(frozen.get('text', '')))}",
            f"- Source: {frozen.get('source', '?')}",
        ])
        if timing.get("asr_cached"):
            lines.append(f"- ASR this session: {timing.get('whisper_sec', 0)}s (cache load)")
            lines.append(f"- ASR original: {timing.get('whisper_original_sec', frozen.get('elapsed_sec', '?'))}s")
        else:
            lines.append(f"- Whisper time: {timing.get('whisper_sec', frozen.get('elapsed_sec', '?'))}s")
        lines.append("")

    if gold_info:
        lines.extend([
            "## Gold corpus",
            "",
            f"- Clip ID: `{gold_info.get('clip_id') or '—'}`",
            f"- Human reviewed: {gold_info.get('human_reviewed', False)}",
            f"- {gold_info.get('message', '')}",
            "",
        ])

    if benchmark:
        wer = benchmark.get("wer")
        ent = benchmark.get("entity_f1")
        lines.append("## ASR benchmark")
        lines.append("")
        if wer:
            lines.append(
                f"- **WER:** {wer['wer'] * 100:.1f}% "
                f"({wer['errors']} errors / {wer['ref_words']} ref words)"
            )
        else:
            lines.append("- **WER:** skipped (no human gold)")
        if ent and ent.get("f1") is not None:
            lines.append(
                f"- **Entity F1:** {ent['f1'] * 100:.1f}% "
                f"(P={ent['precision']} R={ent['recall']})"
            )
        if benchmark.get("candidate_written"):
            lines.append(f"- Gold candidate: `{benchmark['candidate_written']}`")
        lines.append("")

    if comparison.get("winners"):
        w = comparison["winners"]
        lines.extend([
            "## Framework comparison",
            "",
            f"- **Reliability:** {w.get('reliability')}",
            f"- **Adaptability:** {w.get('adaptability')}",
            f"- **Speed (orchestration):** {w.get('speed')}",
            f"- **Extraction:** {w.get('extraction_quality')}",
            "",
        ])
        if comparison.get("speed_note"):
            lines.append(f"_Speed note: {comparison['speed_note']}_")
            lines.append("")
        lines.extend([
            "| Framework | Success | Time (s) | Errors | Transcript chars |",
            "|-----------|---------|----------|--------|------------------|",
        ])
        for r in results:
            lines.append(
                f"| {r['framework']} | {r['success']} | {r['elapsed_sec']} | "
                f"{len(r.get('errors') or [])} | {len(r.get('transcript') or '')} |"
            )
        lines.append("")

    lines.extend(["## Per-framework outputs", ""])
    for r in results:
        lines.append(f"- `{r['framework']}` → see `reports/{r['framework']}.md`")
    lines.append("")

    return "\n".join(lines)


def save_session_report(
    session_work: Path,
    *,
    session_id: str,
    filename: str,
    whisper_model: str,
    results: list[dict[str, Any]],
    comparison: dict[str, Any] | None = None,
    benchmark: dict[str, Any] | None = None,
    gold_info: dict[str, Any] | None = None,
    frozen: dict[str, Any] | None = None,
    event_log: list[dict[str, Any]] | None = None,
    ui_report: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Write JSON + Markdown reports under work/{session}/ and reports/{session}/."""
    session_work.mkdir(parents=True, exist_ok=True)
    reports_dir = session_work / "reports"
    reports_dir.mkdir(exist_ok=True)

    comparison = comparison or {}
    payload: dict[str, Any] = {
        "session_id": session_id,
        "filename": filename,
        "whisper_model": whisper_model,
        "generated_at": _utc_now(),
        "frozen_transcript": frozen,
        "gold_status": gold_info,
        "benchmark": benchmark,
        "comparison": comparison,
        "results": results,
        "ui_report": ui_report,
    }

    json_path = session_work / "final_report.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = session_work / "final_report.md"
    md_path.write_text(
        _summary_md(
            session_id=session_id,
            filename=filename,
            whisper_model=whisper_model,
            results=results,
            comparison=comparison,
            benchmark=benchmark,
            gold_info=gold_info,
            frozen=frozen,
            ui_report=ui_report,
        ),
        encoding="utf-8",
    )

    framework_paths: dict[str, str] = {}
    for result in results:
        fw = result.get("framework", "unknown")
        fw_path = reports_dir / f"{fw}.md"
        fw_path.write_text(_framework_md(result), encoding="utf-8")
        framework_paths[fw] = str(fw_path)

    events_path = session_work / "events.ndjson"
    if event_log:
        with events_path.open("w", encoding="utf-8") as handle:
            for ev in event_log:
                handle.write(json.dumps(ev, ensure_ascii=False) + "\n")

    archive_dir = REPORTS_ROOT / session_id
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_json = archive_dir / "final_report.json"
    archive_md = archive_dir / "final_report.md"
    archive_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    archive_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")

    paths = {
        "session_dir": str(session_work),
        "final_report_json": str(json_path),
        "final_report_md": str(md_path),
        "session_log": str(session_work / "session.log"),
        "events_ndjson": str(events_path) if event_log else "",
        "archive_dir": str(archive_dir),
        "archive_md": str(archive_md),
        **{f"report_{k}": v for k, v in framework_paths.items()},
    }
    return paths
