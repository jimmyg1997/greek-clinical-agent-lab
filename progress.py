"""Live progress events — loguru (laptop) + UI stream + flow-node mapping."""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable

from loguru import logger

WEBAPP_DIR = Path(__file__).resolve().parent
LOG_DIR = WEBAPP_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "pipeline.log"

_callback: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar(
    "progress_callback", default=None
)
_upload_key: ContextVar[str | None] = ContextVar("upload_key", default=None)
_framework: ContextVar[str] = ContextVar("progress_framework", default="system")
_session_sink_id: ContextVar[int | None] = ContextVar("session_sink_id", default=None)
_session_events: ContextVar[list[dict[str, Any]] | None] = ContextVar("session_events", default=None)


def set_upload_key(path: Path | str) -> None:
    _upload_key.set(str(path))


def get_upload_key() -> str | None:
    return _upload_key.get()


def start_session_capture(session_work: Path) -> Path:
    """Per-run log file + in-memory event list for final report."""
    session_work.mkdir(parents=True, exist_ok=True)
    session_log = session_work / "session.log"
    _session_events.set([])
    sink_id = logger.add(
        session_log,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {message}",
        level="DEBUG",
        enqueue=True,
    )
    _session_sink_id.set(sink_id)
    logger.info("Session log started → {}", session_log)
    return session_log


def stop_session_capture() -> list[dict[str, Any]]:
    sink_id = _session_sink_id.get()
    if sink_id is not None:
        logger.remove(sink_id)
        _session_sink_id.set(None)
    events = _session_events.get() or []
    _session_events.set(None)
    return events


def record_session_event(event: dict[str, Any]) -> None:
    bucket = _session_events.get()
    if bucket is not None:
        bucket.append(event)

# Maps emit step → flowchart node id (per framework tab)
STEP_TO_FLOW: dict[str, str] = {
    "upload": "upload",
    "preprocess": "preprocess",
    "whisper": "whisper",
    "ner": "ner",
    "pipeline": "start",
    "graph:transcribe": "transcribe",
    "graph:linguistics_qa": "linguistics_qa",
    "graph:extract": "extract",
    "graph:enrich_validate": "validate",
    "graph:validate": "validate",
    "graph:format": "format",
    "graph:fail": "fail",
    "actor": "actors",
    "crew": "crew",
}

FRAMEWORK_STEPS: dict[str, list[str]] = {
    "autogen": ["start", "preprocess", "whisper", "actors", "ner", "risk", "validate", "report"],
    "langgraph": [
        "start", "transcribe", "linguistics_qa", "extract", "validate", "format", "report",
    ],
    "crewai": ["start", "preprocess", "whisper", "crew", "risk", "validate", "report"],
}


def _resolve_flow_node(step: str, framework: str) -> str:
    if step in STEP_TO_FLOW:
        return STEP_TO_FLOW[step]
    if step.startswith("graph:"):
        return step.split(":", 1)[1]
    if framework == "autogen" and step == "ner":
        return "ner"
    if step == "pipeline" and "complete" in step:
        return "report"
    return step


def emit(step: str, detail: str, **extra: Any) -> None:
    """Emit progress → loguru file/stdout + optional NDJSON stream callback."""
    fw = _framework.get()
    flow_node = extra.pop("flow_node", None) or _resolve_flow_node(step, fw)
    level = extra.pop("level", "info")

    event: dict[str, Any] = {
        "type": "progress",
        "framework": fw,
        "step": step,
        "detail": detail,
        "flow_node": flow_node,
        "ts": time.time(),
    }
    event.update(extra)

    log_msg = f"[{fw.upper()}] {step} — {detail}"
    if level == "error":
        logger.error(log_msg)
    elif level == "warning":
        logger.warning(log_msg)
    else:
        logger.info(log_msg)

    record_session_event(event)

    cb = _callback.get()
    if cb is not None:
        cb(event)


@contextmanager
def framework_run(framework: str, callback: Callable[[dict[str, Any]], None] | None = None):
    tok_fw = _framework.set(framework)
    tok_cb = _callback.set(callback) if callback else None
    try:
        yield
    finally:
        _framework.reset(tok_fw)
        if tok_cb is not None:
            _callback.reset(tok_cb)


def configure_logging() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss.SSS}</green> | <level>{level:<8}</level> | <cyan>{message}</cyan>",
        level="INFO",
        colorize=True,
    )
    logger.add(
        LOG_FILE,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        enqueue=True,
    )
    logger.info("Loguru configured — log file: {}", LOG_FILE)


def tail_logs(lines: int = 200) -> list[str]:
    if not LOG_FILE.exists():
        return []
    text = LOG_FILE.read_text(encoding="utf-8", errors="replace")
    return text.strip().splitlines()[-lines:]
