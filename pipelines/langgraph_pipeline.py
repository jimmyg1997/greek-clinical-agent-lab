"""LangGraph strict clinical guardrail — linguistics → extract → validate/enrich → format."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph

from clinical_enrichment import run_linguistics_qa, validate_enriched_report
from pipeline_result import PipelineResult

from utils import (
    extract_medical_entities,
    finalize_clinical_report,
    format_markdown_report,
    preprocess_audio,
    transcribe_greek,
)


def _log(state: dict[str, Any], line: str) -> list[str]:
    trace = list(state.get("trace", []))
    trace.append(line)
    return trace


def _retry_count(state: dict[str, Any]) -> int:
    return int(state.get("retry_count") or 0)


def node_transcribe(state: dict[str, Any]) -> dict[str, Any]:
    audio = Path(state["audio_path"])
    work = Path(state["work_dir"])
    normalized, logs = preprocess_audio(audio, work / "audio")
    transcript, _ = transcribe_greek(normalized)
    trace = _log(state, f"transcribe: {logs}")
    trace.append(f"transcript length={len(transcript)} chars")
    return {"transcript": transcript, "trace": trace, "status": "pending", "retry_count": 0}


def node_linguistics_qa(state: dict[str, Any]) -> dict[str, Any]:
    transcript = state.get("transcript", "")
    qa = run_linguistics_qa(transcript)
    trace = _log(state, f"linguistics_qa: warnings={len(qa.get('warnings', []))}")
    return {
        "linguistic_qa": qa,
        "transcript": transcript,
        "trace": trace,
        "retry_count": _retry_count(state),
    }


def node_extract(state: dict[str, Any]) -> dict[str, Any]:
    transcript = state.get("transcript", "")
    if not transcript:
        trace = _log(state, "extract error: missing transcript in graph state")
        return {
            "entities": {},
            "validation_errors": ["missing transcript"],
            "status": "failed",
            "trace": trace,
            "retry_count": _retry_count(state),
        }
    extra = ""
    if state.get("validation_errors"):
        extra = f"Fix validation errors: {state['validation_errors']}"
    try:
        data, _ = extract_medical_entities(transcript, extra_instruction=extra)
    except Exception as exc:
        trace = _log(state, f"extract error: {exc}")
        return {
            "entities": {},
            "validation_errors": [str(exc)],
            "status": "failed",
            "trace": trace,
            "retry_count": _retry_count(state),
        }
    trace = _log(state, "extract: NER complete")
    return {
        "entities": data,
        "transcript": transcript,
        "trace": trace,
        "status": "pending",
        "retry_count": _retry_count(state),
    }


def node_enrich_validate(state: dict[str, Any]) -> dict[str, Any]:
    """Evidence linking + risk + safety + schema validation (single deterministic step)."""
    if state.get("status") == "failed":
        return {
            "trace": _log(state, "enrich_validate: skipped"),
            "retry_count": _retry_count(state),
            "transcript": state.get("transcript", ""),
        }

    transcript = state.get("transcript", "")
    raw = dict(state.get("entities") or {})
    enriched = finalize_clinical_report(transcript, raw)
    ok, errors = validate_enriched_report(transcript, enriched)
    trace = _log(state, f"enrich_validate: ok={ok} errors={len(errors)}")
    risk = enriched.get("risk_assessment") or {}
    trace.append(
        f"risk ideation={risk.get('ideation')} supervisor={risk.get('requires_supervisor_review')}"
    )

    base = {"entities": enriched, "transcript": transcript, "trace": trace}
    if ok:
        return {**base, "validation_errors": [], "status": "ok", "retry_count": _retry_count(state)}

    retries = _retry_count(state) + 1
    max_r = int(state.get("max_retries") or 2)
    if retries >= max_r:
        return {
            **base,
            "validation_errors": errors,
            "status": "failed",
            "retry_count": retries,
        }
    return {
        **base,
        "validation_errors": errors,
        "status": "retry",
        "retry_count": retries,
    }


def node_format(state: dict[str, Any]) -> dict[str, Any]:
    trace = _log(state, "format: draft chart ready")
    return {
        "status": "ok",
        "trace": trace,
        "retry_count": _retry_count(state),
        "entities": state.get("entities") or {},
        "transcript": state.get("transcript", ""),
    }


def node_fail(state: dict[str, Any]) -> dict[str, Any]:
    trace = _log(state, "fail: validation exhausted")
    return {
        "status": "failed",
        "trace": trace,
        "retry_count": _retry_count(state),
        "entities": state.get("entities") or {},
        "transcript": state.get("transcript", ""),
        "validation_errors": state.get("validation_errors") or [],
    }


def route_after_validate(state: dict[str, Any]) -> str:
    status = state.get("status")
    if status == "ok":
        return "format"
    if status == "retry":
        return "extract"
    return "fail"


def _node_progress_detail(node: str, update: dict[str, Any]) -> str:
    mapping = {
        "transcribe": "Node transcribe — Whisper",
        "linguistics_qa": "Node linguistics_qa — ASR quality",
        "extract": "Node extract — GPT NER",
        "enrich_validate": "Node enrich_validate — evidence + risk + safety",
        "format": "Node format — draft chart",
        "fail": "Node fail — stop",
    }
    return mapping.get(node, f"Node {node}")


def run_langgraph_pipeline(audio_path: Path, work_dir: Path) -> PipelineResult:
    from progress import emit

    t0 = time.perf_counter()
    out = PipelineResult(framework="langgraph")
    emit(
        "pipeline",
        "LangGraph: transcribe → linguistics_qa → extract → enrich_validate → format",
    )

    graph = StateGraph(dict)
    graph.add_node("transcribe", node_transcribe)
    graph.add_node("linguistics_qa", node_linguistics_qa)
    graph.add_node("extract", node_extract)
    graph.add_node("enrich_validate", node_enrich_validate)
    graph.add_node("format", node_format)
    graph.add_node("fail", node_fail)

    graph.set_entry_point("transcribe")
    graph.add_edge("transcribe", "linguistics_qa")
    graph.add_edge("linguistics_qa", "extract")
    graph.add_edge("extract", "enrich_validate")
    graph.add_conditional_edges(
        "enrich_validate",
        route_after_validate,
        {"format": "format", "extract": "extract", "fail": "fail"},
    )
    graph.add_edge("format", END)
    graph.add_edge("fail", END)

    app = graph.compile()
    initial: dict[str, Any] = {
        "audio_path": str(audio_path),
        "work_dir": str(work_dir),
        "transcript": "",
        "entities": {},
        "linguistic_qa": {},
        "validation_errors": [],
        "retry_count": 0,
        "max_retries": 2,
        "status": "pending",
        "trace": [],
    }

    try:
        final = app.invoke(initial, config={"recursion_limit": 15})
        for node in ("transcribe", "linguistics_qa", "extract", "enrich_validate", "format"):
            emit(f"graph:{node}", _node_progress_detail(node, {}))
    except Exception as exc:
        out.elapsed_sec = time.perf_counter() - t0
        out.success = False
        out.errors.append(str(exc))
        out.trace = initial.get("trace", []) + [f"graph error: {exc}"]
        return out

    out.elapsed_sec = time.perf_counter() - t0
    out.trace = final.get("trace", [])
    out.transcript = final.get("transcript", "")
    out.fix_attempts = final.get("retry_count", 0)
    out.report_json = final.get("entities", {})

    if final.get("status") == "ok" and out.report_json:
        ok, errors = validate_enriched_report(out.transcript, out.report_json)
        out.success = ok
        out.errors = errors
        out.markdown = format_markdown_report(out.report_json)
    else:
        out.success = False
        out.errors = final.get("validation_errors", ["validation failed"])

    emit("pipeline", f"LangGraph complete — success={out.success}, retries={out.fix_attempts}")
    return out
