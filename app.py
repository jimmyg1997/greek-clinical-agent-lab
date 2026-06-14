"""FastAPI web app — upload Greek clinical audio, run 3 framework pipelines."""

from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from metrics import metrics_response, record_framework_done, record_framework_start, record_step, record_transcript_chars
from progress import (
    FRAMEWORK_STEPS,
    configure_logging,
    emit,
    framework_run,
    record_session_event,
    set_upload_key,
    start_session_capture,
    stop_session_capture,
    tail_logs,
)
from final_report_builder import build_final_report
from session_report import save_session_report

load_dotenv(override=True)
configure_logging()
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

WEBAPP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = WEBAPP_DIR / "uploads"
WORK_DIR = WEBAPP_DIR / "work"
STATIC_DIR = WEBAPP_DIR / "static"

UPLOAD_DIR.mkdir(exist_ok=True)
WORK_DIR.mkdir(exist_ok=True)
REPORTS_DIR = WEBAPP_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Greek Clinical Audio — Framework Comparison")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

RUNNERS = {
    "autogen": ("pipelines.autogen_pipeline", "run_autogen_pipeline"),
    "langgraph": ("pipelines.langgraph_pipeline", "run_langgraph_pipeline"),
    "crewai": ("pipelines.crewai_pipeline", "run_crewai_pipeline"),
}

GRAFANA_URL = os.environ.get("GRAFANA_URL", "http://localhost:3000")


def _result_to_dict(r: Any) -> dict[str, Any]:
    return {
        "framework": r.framework,
        "success": r.success,
        "transcript": r.transcript,
        "report_json": r.report_json,
        "markdown": r.markdown,
        "trace": r.trace,
        "errors": r.errors,
        "fix_attempts": r.fix_attempts,
        "elapsed_sec": round(r.elapsed_sec, 2),
    }


def _extraction_quality_key(result: dict[str, Any]) -> tuple[float, int, int]:
    """Evidence match rate + safety pass + fewer errors (no gold required)."""
    report = result.get("report_json") or {}
    evidence = report.get("symptom_evidence") or []
    matched = sum(1 for e in evidence if isinstance(e, dict) and e.get("matched"))
    total = max(len(evidence), 1)
    safety = 1 if (report.get("safety_check") or {}).get("pass", True) else 0
    return (matched / total, safety, -len(result.get("errors") or []))


def _compare(results: list[dict[str, Any]]) -> dict[str, Any]:
    def _reliability_key(x: dict[str, Any]) -> tuple:
        flags = (x.get("report_json") or {}).get("safety_check", {}).get("hallucination_flags") or []
        return (x["success"], -len(x["errors"]), -len(flags))

    winners = {
        "reliability": max(results, key=_reliability_key)["framework"],
        "adaptability": max(results, key=lambda x: x["fix_attempts"])["framework"],
        "speed": min(results, key=lambda x: x["elapsed_sec"])["framework"],
        "extraction_quality": max(results, key=_extraction_quality_key)["framework"],
    }
    speed_note = "lowest orchestration elapsed_sec (Whisper excluded — shared frozen transcript)"
    by_fw = {r["framework"]: r for r in results}
    crew = by_fw.get("crewai")
    fastest = by_fw.get(winners["speed"])
    if crew and fastest and crew["elapsed_sec"] > fastest["elapsed_sec"] * 2:
        speed_note += (
            f". CrewAI ~{crew['elapsed_sec']:.0f}s vs {fastest['framework']} "
            f"~{fastest['elapsed_sec']:.0f}s — 4 sequential agent roles"
        )
    return {
        "reliability_note": "success + fewest validation/safety errors",
        "adaptability_note": "most audio fix / retry attempts",
        "speed_note": speed_note,
        "extraction_note": "best symptom evidence linking + safety pass",
        "winners": winners,
    }


def _parse_chosen(frameworks: str) -> list[str]:
    chosen = [f.strip().lower() for f in frameworks.split(",") if f.strip()]
    allowed = set(RUNNERS)
    if not chosen or not set(chosen).issubset(allowed):
        raise HTTPException(status_code=400, detail=f"frameworks must be subset of {allowed}")
    return chosen


async def _save_upload(file: UploadFile) -> tuple[str, Path, Path, str]:
    if not os.environ.get("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=400,
            detail="OPENAI_API_KEY not set. Add it to webapp/.env or export it.",
        )

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    session = uuid.uuid4().hex[:12]
    audio_path = UPLOAD_DIR / f"{session}{suffix}"
    session_work = WORK_DIR / session

    content = await file.read()
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 100 MB)")
    audio_path.write_bytes(content)
    session_work.mkdir(parents=True, exist_ok=True)
    return session, audio_path, session_work, file.filename or "audio.wav"


def _run_pipelines(
    chosen: list[str],
    audio_path: Path,
    session_work: Path,
    event_sink: queue.Queue[dict[str, Any] | None] | None = None,
    *,
    session_id: str = "",
    filename: str = "audio.wav",
    whisper_model: str = "large-v2",
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    results: list[dict[str, Any]] = []
    wall_t0 = time.perf_counter()
    final_report: dict[str, Any] = {}
    report_paths: dict[str, str] = {}

    def push(event: dict[str, Any]) -> None:
        record_session_event(event)
        if event.get("type") == "progress":
            record_step(event.get("framework", "system"), event.get("step", "unknown"))
        if event_sink is not None:
            event_sink.put(event)

    from asr_benchmark import run_asr_benchmark
    from gold_lookup import gold_status_for_upload
    from transcript_store import ensure_frozen_transcript

    start_session_capture(session_work)
    frozen = None
    gold_info: dict[str, Any] = {}
    benchmark: dict[str, Any] = {}
    whisper_session_sec = 0.0

    try:
        gold_info = gold_status_for_upload(filename)
        push({
            "type": "gold_status",
            "gold": gold_info,
            "whisper_model": whisper_model,
        })

        whisper_t0 = time.perf_counter()
        frozen = ensure_frozen_transcript(
            audio_path,
            session_work,
            session_id=session_id,
            filename=filename,
            whisper_model=whisper_model,
        )
        whisper_session_sec = round(time.perf_counter() - whisper_t0, 2)
        push({
            "type": "transcript_frozen",
            "session": session_id,
            "chars": len(frozen.text),
            "model": frozen.whisper_model,
            "source": frozen.source,
            "elapsed_sec": round(frozen.elapsed_sec, 2),
            "path": str(session_work / "frozen_transcript.json"),
        })
        record_transcript_chars(len(frozen.text))

        for idx, key in enumerate(chosen, start=1):
            mod_path, fn_name = RUNNERS[key]
            record_framework_start(key)
            push({
                "type": "framework_start",
                "framework": key,
                "index": idx,
                "total": len(chosen),
                "steps": FRAMEWORK_STEPS.get(key, []),
            })

            def on_progress(event: dict[str, Any]) -> None:
                push(event)

            try:
                import importlib

                mod = importlib.import_module(mod_path)
                run = getattr(mod, fn_name)
                with framework_run(key, on_progress):
                    result = _result_to_dict(run(audio_path, session_work / key))
                record_transcript_chars(len(result.get("transcript") or ""))
                record_framework_done(key, result["success"], result["elapsed_sec"])
                results.append(result)
                push({"type": "framework_done", "framework": key, "result": result})
            except Exception as exc:
                logger.exception("[{}] pipeline crashed", key)
                record_framework_done(key, False, 0.0)
                failed = {
                    "framework": key,
                    "success": False,
                    "transcript": "",
                    "report_json": {},
                    "markdown": "",
                    "trace": [],
                    "errors": [str(exc)],
                    "fix_attempts": 0,
                    "elapsed_sec": 0.0,
                }
                results.append(failed)
                push({"type": "framework_done", "framework": key, "result": failed, "error": str(exc)})

        best_report = next((r for r in results if r.get("success") and r.get("report_json")), None)
        if frozen:
            benchmark = run_asr_benchmark(
                filename,
                frozen.text,
                session_work,
                report_json=best_report.get("report_json") if best_report else None,
            )
            push({"type": "benchmark", "benchmark": benchmark})
    finally:
        comparison = _compare(results) if len(results) > 1 else {}
        event_log = stop_session_capture()
        frozen_payload = None
        if frozen is not None:
            frozen_payload = {
                "text": frozen.text,
                "chars": len(frozen.text),
                "model": frozen.whisper_model,
                "source": frozen.source,
                "elapsed_sec": round(frozen.elapsed_sec, 2),
            }
        wall_elapsed = round(time.perf_counter() - wall_t0, 2)
        final_report = build_final_report(
            session_id=session_id,
            filename=filename,
            whisper_model=whisper_model,
            results=results,
            comparison=comparison,
            benchmark=benchmark or None,
            frozen=frozen_payload,
            wall_elapsed_sec=wall_elapsed,
            whisper_session_sec=whisper_session_sec,
        )
        report_paths = save_session_report(
            session_work,
            session_id=session_id,
            filename=filename,
            whisper_model=whisper_model,
            results=results,
            comparison=comparison,
            benchmark=benchmark or None,
            gold_info=gold_info or None,
            frozen=frozen_payload,
            event_log=event_log,
            ui_report=final_report,
        )
        final_report["report_paths"] = report_paths
        emit(
            "pipeline",
            f"Final report saved → {report_paths['final_report_md']}",
            flow_node="report",
        )
        push({"type": "final_report", "report": final_report})
        push({"type": "report_saved", "paths": report_paths})

    return results, report_paths, final_report


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    from local_whisper import whisper_status

    has_key = bool(os.environ.get("OPENAI_API_KEY"))
    ws = whisper_status()
    return {
        "ok": True,
        "openai_key_set": has_key,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "transcribe_backend": ws["backend"],
        "whisper_model": ws["model"],
        "whisper_device": ws["device"],
        "whisper_device_label": ws["device_label"],
        "whisper_compute_type": ws["compute_type"],
        "whisper_gpu_available": ws["gpu_available"],
        "whisper_cuda_count": ws["cuda_device_count"],
        "whisper_is_apple_silicon": ws["is_apple_silicon"],
        "whisper_device_note": ws["device_note"],
        "whisper_model_options": ws["model_options"],
        "whisper_default_model": ws["default_model"],
        "grafana_url": GRAFANA_URL,
        "log_file": str(WEBAPP_DIR / "logs" / "pipeline.log"),
        "reports_dir": str(REPORTS_DIR),
        "work_dir": str(WORK_DIR),
        "framework_steps": FRAMEWORK_STEPS,
        "privacy_note": "Audio transcribed locally by default; only text goes to OpenAI for NER.",
    }


@app.get("/api/logs")
async def recent_logs(lines: int = 300, session: str | None = None) -> dict[str, Any]:
    if session:
        session_log = WORK_DIR / session / "session.log"
        if session_log.exists():
            text = session_log.read_text(encoding="utf-8", errors="replace")
            session_lines = text.strip().splitlines()[-min(lines, 1000) :]
            return {"lines": session_lines, "path": str(session_log), "scope": "session"}
    return {
        "lines": tail_logs(min(lines, 1000)),
        "path": str(WEBAPP_DIR / "logs" / "pipeline.log"),
        "scope": "global",
    }


@app.get("/api/sessions/{session_id}/report")
async def get_session_report(session_id: str, format: str = "json") -> Response:
    work_json = WORK_DIR / session_id / "final_report.json"
    work_md = WORK_DIR / session_id / "final_report.md"
    archive_json = REPORTS_DIR / session_id / "final_report.json"
    archive_md = REPORTS_DIR / session_id / "final_report.md"

    if format == "md":
        for path in (work_md, archive_md):
            if path.exists():
                return Response(content=path.read_text(encoding="utf-8"), media_type="text/markdown")
        raise HTTPException(status_code=404, detail="Report not found")

    for path in (work_json, archive_json):
        if path.exists():
            return Response(content=path.read_text(encoding="utf-8"), media_type="application/json")
    raise HTTPException(status_code=404, detail="Report not found")


@app.get("/api/sessions/{session_id}/files")
async def list_session_files(session_id: str) -> dict[str, Any]:
    session_work = WORK_DIR / session_id
    if not session_work.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    files = []
    for path in sorted(session_work.rglob("*")):
        if path.is_file():
            files.append({"path": str(path), "name": path.name, "size": path.stat().st_size})
    return {"session": session_id, "files": files}


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    body, content_type = metrics_response()
    return Response(content=body, media_type=content_type)


@app.post("/api/process")
async def process_audio(
    file: UploadFile = File(...),
    frameworks: str = Form(default="autogen,langgraph,crewai"),
    whisper_model: str = Form(default="large-v2"),
) -> dict[str, Any]:
    chosen = _parse_chosen(frameworks)
    session, audio_path, session_work, filename = await _save_upload(file)
    emit("upload", f"Saved {filename} → session {session}", session=session, flow_node="upload")
    set_upload_key(f"session:{session}")
    results, report_paths, final_report = _run_pipelines(
        chosen,
        audio_path,
        session_work,
        session_id=session,
        filename=filename,
        whisper_model=whisper_model.strip() or "large-v2",
    )
    return {
        "session": session,
        "filename": filename,
        "results": results,
        "comparison": _compare(results) if len(results) > 1 else {},
        "report_paths": report_paths,
        "final_report": final_report,
    }


@app.post("/api/process/stream")
async def process_audio_stream(
    file: UploadFile = File(...),
    frameworks: str = Form(default="autogen,langgraph,crewai"),
    whisper_model: str = Form(default="large-v2"),
) -> StreamingResponse:
    chosen = _parse_chosen(frameworks)
    session, audio_path, session_work, filename = await _save_upload(file)

    def generate() -> Iterator[str]:
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def worker() -> None:
            try:
                set_upload_key(f"session:{session}")
                model = whisper_model.strip() or "large-v2"
                from audio_utils import audio_duration_sec, format_duration, estimate_whisper_sec
                from local_whisper import whisper_status

                dur = audio_duration_sec(audio_path)
                ws = whisper_status()
                lo, hi = 0, 0
                estimate_note = ""
                if dur:
                    lo, hi = estimate_whisper_sec(dur, model, ws["device"])
                    estimate_note = (
                        f" · ~{lo // 60}–{hi // 60} min Whisper on {ws['device_label']}"
                    )

                emit(
                    "upload",
                    f"Saved {filename} ({audio_path.stat().st_size // 1024} KB, {format_duration(dur)}){estimate_note}",
                    session=session,
                    flow_node="upload",
                    audio_duration_sec=dur,
                )
                q.put({
                    "type": "session",
                    "session": session,
                    "filename": filename,
                    "frameworks": chosen,
                    "audio_duration_sec": dur,
                    "whisper_estimate_min": [lo // 60, hi // 60] if dur else None,
                    "whisper_model": model,
                    "whisper_device": ws["device"],
                    "whisper_device_label": ws["device_label"],
                    "whisper_compute_type": ws["compute_type"],
                })
                results, report_paths, final_report = _run_pipelines(
                    chosen,
                    audio_path,
                    session_work,
                    q,
                    session_id=session,
                    filename=filename,
                    whisper_model=model,
                )
                comparison = _compare(results) if len(results) > 1 else {}
                q.put({
                    "type": "complete",
                    "session": session,
                    "filename": filename,
                    "whisper_model": model,
                    "results": results,
                    "comparison": comparison,
                    "report_paths": report_paths,
                    "final_report": final_report,
                })
            except Exception as exc:
                logger.exception("Stream worker failed")
                stop_session_capture()
                q.put({"type": "error", "detail": str(exc)})
            finally:
                q.put(None)

        threading.Thread(target=worker, daemon=True).start()

        while True:
            item = q.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8765, reload=True)
