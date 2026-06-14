"""Structured final report for web UI + JSON export."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from asr_benchmark import entity_f1
from gold_lookup import gold_status_for_upload, load_reference_text

FW_LABELS = {
    "autogen": "AutoGen",
    "langgraph": "LangGraph",
    "crewai": "CrewAI",
}

FW_NOTES = {
    "autogen": "Actor runtime — orchestrator → data engineer → clinical reviewer. Best for learning message traces.",
    "langgraph": "Deterministic graph with validate/retry. Fastest orchestration; best production guardrails.",
    "crewai": "4-agent medical board (sequential roles). Slower than LangGraph; verify diagnoses and evidence spans.",
}

_CACHED_ASR_SOURCES = frozenset({"file_cache", "session_file"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _symptoms_list(report: dict[str, Any]) -> list[str]:
    raw = report.get("patient_symptoms") or []
    return [str(s) for s in raw] if isinstance(raw, list) else []


def _framework_row(result: dict[str, Any], reference: str) -> dict[str, Any]:
    fw = result.get("framework", "unknown")
    report = result.get("report_json") or {}
    ent = entity_f1(reference, report) if reference else None
    meds = report.get("medications") or []
    risk = report.get("risk_assessment") or {}
    evidence = report.get("symptom_evidence") or []
    matched_ev = sum(1 for e in evidence if isinstance(e, dict) and e.get("matched"))
    return {
        "framework": fw,
        "label": FW_LABELS.get(fw, fw),
        "note": FW_NOTES.get(fw, ""),
        "elapsed_sec": result.get("elapsed_sec", 0),
        "success": bool(result.get("success")),
        "errors": result.get("errors") or [],
        "errors_count": len(result.get("errors") or []),
        "fix_attempts": result.get("fix_attempts", 0),
        "transcript_chars": len(result.get("transcript") or ""),
        "symptoms": _symptoms_list(report),
        "symptoms_count": len(_symptoms_list(report)),
        "diagnoses": report.get("diagnoses") or [],
        "medications_count": len(meds) if isinstance(meds, list) else 0,
        "vitals_count": len((report.get("vitals") or {})),
        "entity_f1": ent,
        "notes_preview": (report.get("notes") or "")[:280],
        "risk": risk,
        "symptom_evidence": evidence,
        "evidence_matched": matched_ev,
        "evidence_total": len(evidence),
        "requires_supervisor_review": bool(risk.get("requires_supervisor_review")),
        "safety_pass": (report.get("safety_check") or {}).get("pass", True),
        "linguistic_warnings": (report.get("linguistic_qa") or {}).get("warnings") or [],
    }


def build_timing_block(
    *,
    frozen: dict[str, Any] | None,
    whisper_session_sec: float,
    orchestration_sec: float,
    session_wall_sec: float | None,
) -> dict[str, Any]:
    """Separate cached ASR history from this session's wall clock."""
    source = str((frozen or {}).get("source") or "")
    original_whisper = float((frozen or {}).get("elapsed_sec") or 0)
    cached = source in _CACHED_ASR_SOURCES
    whisper_this = float(whisper_session_sec or 0)
    orch = float(orchestration_sec or 0)
    wall = float(session_wall_sec or 0)

    if cached:
        overhead = max(0.0, round(wall - orch - whisper_this, 2))
        return {
            "asr_cached": True,
            "asr_source": source,
            "bar_mode": "session",
            "whisper_sec": whisper_this,
            "whisper_original_sec": original_whisper,
            "orchestration_sec": orch,
            "overhead_sec": overhead,
            "session_wall_sec": wall,
            "total_sec": wall,
        }

    whisper_live = whisper_this if whisper_this > 0 else original_whisper
    total = wall if wall > 0 else round(whisper_live + orch, 2)
    overhead = max(0.0, round(total - orch - whisper_live, 2))
    return {
        "asr_cached": False,
        "asr_source": source or "whisper",
        "bar_mode": "full",
        "whisper_sec": whisper_live,
        "whisper_original_sec": None,
        "orchestration_sec": orch,
        "overhead_sec": overhead,
        "session_wall_sec": wall,
        "total_sec": total,
    }


def _build_takeaway(
    *,
    whisper_model: str,
    timing: dict[str, Any],
    orch_total: float,
    winners: dict[str, str],
    benchmark: dict[str, Any] | None,
) -> str:
    parts: list[str] = []
    if timing.get("asr_cached"):
        orig = timing.get("whisper_original_sec") or 0
        wall = timing.get("session_wall_sec") or 0
        parts.append(
            f"Cached transcript ({whisper_model}) — original ASR {orig:.0f}s, "
            f"this session {wall:.0f}s (orchestration {orch_total}s)."
        )
    else:
        whisper = timing.get("whisper_sec") or 0
        wall = timing.get("session_wall_sec") or 0
        parts.append(
            f"Whisper ({whisper_model}) {whisper:.0f}s + orchestration {orch_total}s "
            f"(session wall {wall:.0f}s)."
        )
    if winners.get("speed"):
        parts.append(f"{FW_LABELS.get(winners['speed'], winners['speed'])} was fastest.")
    if benchmark and benchmark.get("wer"):
        w = benchmark["wer"]["wer"]
        parts.append(f"ASR WER vs gold: {w * 100:.1f}%.")
    return " ".join(parts)


def _recommendations(
    comparison: dict[str, Any],
    framework_rows: list[dict[str, Any]],
    timing: dict[str, Any],
) -> list[dict[str, str]]:
    winners = comparison.get("winners") or {}
    recs: list[dict[str, str]] = []

    speed = winners.get("speed")
    if speed:
        recs.append({
            "title": f"Fastest orchestration: {FW_LABELS.get(speed, speed)}",
            "body": "Measured on identical frozen transcript — Whisper time excluded from speed winner.",
            "tag": speed,
        })

    crew = next((r for r in framework_rows if r["framework"] == "crewai"), None)
    if crew and crew.get("elapsed_sec", 0) > 10:
        recs.append({
            "title": "CrewAI latency: 4 sequential agent roles",
            "body": (
                f"CrewAI took {crew['elapsed_sec']:.1f}s vs LangGraph/AutoGen — expected for a "
                "multi-agent crew with separate LLM calls per role. Trade-off: readable role traces."
            ),
            "tag": "crewai",
        })

    if timing.get("asr_cached"):
        recs.append({
            "title": "ASR cache hit — fast re-runs",
            "body": (
                f"Transcript loaded from {timing.get('asr_source', 'cache')}. "
                f"Original Whisper run was {timing.get('whisper_original_sec', 0):.0f}s; "
                "framework comparison used zero ASR wall time this session."
            ),
            "tag": "system",
        })
    else:
        recs.append({
            "title": "ASR is shared, not per-framework",
            "body": "One Whisper run (ASR-first) feeds all pipelines. Upgrade model once, all frameworks benefit.",
            "tag": "system",
        })

    if crew and crew.get("medications_count", 0) > 0:
        recs.append({
            "title": "CrewAI: verify medications against transcript",
            "body": "Non-empty medications field — confirm every drug appears in source audio before clinical use.",
            "tag": "crewai",
        })

    recs.append({
        "title": "Fair benchmarking",
        "body": "Always freeze transcript before comparing frameworks. Re-runs without audio hit cache in seconds.",
        "tag": "system",
    })
    return recs


def build_final_report(
    *,
    session_id: str,
    filename: str,
    whisper_model: str,
    results: list[dict[str, Any]],
    comparison: dict[str, Any] | None,
    benchmark: dict[str, Any] | None,
    frozen: dict[str, Any] | None,
    report_paths: dict[str, str] | None = None,
    wall_elapsed_sec: float | None = None,
    whisper_session_sec: float = 0.0,
) -> dict[str, Any]:
    comparison = comparison or {}
    gold_info = (benchmark or {}).get("gold_status") or gold_status_for_upload(filename)
    reference = ""
    if gold_info.get("clip_id"):
        reference, _ = load_reference_text(str(gold_info["clip_id"]))

    framework_rows = [_framework_row(r, reference) for r in results]
    orch_total = round(sum(r["elapsed_sec"] for r in framework_rows), 2)
    timing = build_timing_block(
        frozen=frozen,
        whisper_session_sec=whisper_session_sec,
        orchestration_sec=orch_total,
        session_wall_sec=wall_elapsed_sec,
    )

    asr_block: dict[str, Any] = {
        "model": whisper_model,
        "chars": (frozen or {}).get("chars", 0),
        "elapsed_sec": timing["whisper_sec"],
        "elapsed_original_sec": timing.get("whisper_original_sec"),
        "source": timing.get("asr_source", (frozen or {}).get("source", "")),
        "cached": timing.get("asr_cached", False),
        "cached_for_frameworks": True,
    }
    if benchmark and benchmark.get("wer"):
        asr_block["wer"] = benchmark["wer"]

    best_ent = None
    for row in framework_rows:
        ent = row.get("entity_f1")
        if ent and ent.get("f1") is not None:
            if best_ent is None or ent["f1"] > best_ent["f1"]:
                best_ent = {**ent, "framework": row["framework"]}

    winners = comparison.get("winners") or {}
    takeaway = _build_takeaway(
        whisper_model=whisper_model,
        timing=timing,
        orch_total=orch_total,
        winners=winners,
        benchmark=benchmark,
    )

    return {
        "session_id": session_id,
        "filename": filename,
        "whisper_model": whisper_model,
        "generated_at": _utc_now(),
        "session_wall_sec": wall_elapsed_sec,
        "wall_elapsed_sec": wall_elapsed_sec,
        "asr": asr_block,
        "gold": gold_info,
        "benchmark": {
            "wer": benchmark.get("wer") if benchmark else None,
            "entity_f1": benchmark.get("entity_f1") if benchmark else None,
            "best_entity_f1_framework": best_ent,
        },
        "framework_rows": framework_rows,
        "comparison": comparison,
        "timing": timing,
        "recommendations": _recommendations(comparison, framework_rows, timing),
        "takeaway": takeaway.strip(),
        "report_paths": report_paths or {},
    }
