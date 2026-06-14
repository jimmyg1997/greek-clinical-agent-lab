"""Frozen transcript store — one Whisper run per audio, shared across all frameworks."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

WEBAPP_DIR = Path(__file__).resolve().parent
CACHE_DIR = WEBAPP_DIR / "data" / "transcript_cache"
FROZEN_FILENAME = "frozen_transcript.json"

# In-process mirror of the active session transcript (frameworks 2/3 → cache hit).
_active: dict[str, Any] | None = None


@dataclass
class FrozenTranscript:
    session_id: str
    filename: str
    whisper_model: str
    text: str
    elapsed_sec: float
    audio_fingerprint: str
    source: str  # whisper | file_cache | session_file
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audio_fingerprint(audio_path: Path) -> str:
    digest = hashlib.sha256()
    with audio_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:24]


def _cache_path(fingerprint: str, model: str) -> Path:
    safe_model = model.replace("/", "_")
    return CACHE_DIR / f"{fingerprint}_{safe_model}.json"


def _session_frozen_path(session_work: Path) -> Path:
    return session_work / FROZEN_FILENAME


def set_active_frozen(record: FrozenTranscript | dict[str, Any] | None) -> None:
    global _active
    _active = record.to_dict() if isinstance(record, FrozenTranscript) else record


def get_active_frozen() -> dict[str, Any] | None:
    return _active


def load_frozen_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save_frozen(path: Path, record: FrozenTranscript) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_frozen_transcript(
    audio_path: Path,
    session_work: Path,
    *,
    session_id: str,
    filename: str,
    whisper_model: str,
) -> FrozenTranscript:
    """Run Whisper once (or load cache) before any framework pipeline."""
    from local_whisper import transcribe_local
    from progress import emit
    from utils import preprocess_audio, transcribe_greek_cloud

    fingerprint = audio_fingerprint(audio_path)
    session_path = _session_frozen_path(session_work)
    cache_path = _cache_path(fingerprint, whisper_model)

    for path, source in ((session_path, "session_file"), (cache_path, "file_cache")):
        cached = load_frozen_json(path)
        if cached and cached.get("text") and cached.get("whisper_model") == whisper_model:
            record = FrozenTranscript(
                session_id=session_id,
                filename=filename,
                whisper_model=whisper_model,
                text=str(cached["text"]),
                elapsed_sec=float(cached.get("elapsed_sec", 0)),
                audio_fingerprint=fingerprint,
                source=source,
                created_at=float(cached.get("created_at", time.time())),
            )
            set_active_frozen(record)
            emit(
                "whisper",
                f"Cache hit — frozen transcript ({len(record.text)} chars, model={whisper_model}, {source})",
                cached=True,
                flow_node="whisper",
            )
            return record

    emit(
        "whisper",
        f"ASR-first: transcribing with Whisper {whisper_model} (one run for all frameworks)",
        flow_node="whisper",
    )

    from local_whisper import reset_whisper_model

    prev_model = os.environ.get("WHISPER_MODEL")
    if prev_model != whisper_model:
        reset_whisper_model()
    os.environ["WHISPER_MODEL"] = whisper_model
    try:
        normalized, _ = preprocess_audio(audio_path, session_work / "shared_audio")
        backend = os.environ.get("TRANSCRIBE_BACKEND", "local").lower()
        if backend == "cloud":
            text, elapsed = transcribe_greek_cloud(normalized)
        else:
            text, elapsed = transcribe_local(normalized, language="el")
    finally:
        if prev_model is not None:
            os.environ["WHISPER_MODEL"] = prev_model
        elif "WHISPER_MODEL" in os.environ:
            del os.environ["WHISPER_MODEL"]

    record = FrozenTranscript(
        session_id=session_id,
        filename=filename,
        whisper_model=whisper_model,
        text=text,
        elapsed_sec=elapsed,
        audio_fingerprint=fingerprint,
        source="whisper",
        created_at=time.time(),
    )
    save_frozen(session_path, record)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    save_frozen(cache_path, record)
    set_active_frozen(record)
    emit(
        "whisper",
        f"Frozen transcript saved — {len(text)} chars in {elapsed:.0f}s → {session_path.name}",
        elapsed_sec=elapsed,
        flow_node="whisper",
    )
    return record
