"""Local Whisper transcription — audio never leaves this machine."""

from __future__ import annotations

import os
import platform
import time
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

_model: WhisperModel | None = None
_loaded_model_size: str | None = None

WHISPER_MODEL_OPTIONS: list[dict[str, Any]] = [
    {
        "id": "large-v2",
        "label": "large-v2",
        "tag": "recommended",
        "description": "Best Greek helpline accuracy — slower on CPU",
        "default": True,
    },
    {
        "id": "large-v3",
        "label": "large-v3",
        "tag": "newer",
        "description": "Newer large model — try if large-v2 hallucinates",
        "default": False,
    },
    {
        "id": "medium",
        "label": "medium",
        "tag": "balanced",
        "description": "Good trade-off for iteration / shorter clips",
        "default": False,
    },
    {
        "id": "small",
        "label": "small",
        "tag": "fast",
        "description": "Faster — OK for smoke tests, weaker on dialect",
        "default": False,
    },
    {
        "id": "base",
        "label": "base",
        "tag": "dev",
        "description": "Dev only — quick runs, not for benchmarks",
        "default": False,
    },
    {
        "id": "tiny",
        "label": "tiny",
        "tag": "dev",
        "description": "Fastest — low quality",
        "default": False,
    },
]


def _cuda_available() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def resolve_whisper_device() -> dict[str, Any]:
    """Pick device + compute type. CUDA when available; else optimized CPU."""
    configured = os.environ.get("WHISPER_DEVICE", "auto").lower().strip()
    cuda_count = _cuda_available()
    machine = platform.machine().lower()
    is_apple_silicon = machine in ("arm64", "aarch64") and platform.system() == "Darwin"

    if configured in ("cuda", "gpu"):
        device = "cuda" if cuda_count > 0 else "cpu"
    elif configured == "cpu":
        device = "cpu"
    else:
        device = "cuda" if cuda_count > 0 else "cpu"

    compute_type = os.environ.get("WHISPER_COMPUTE_TYPE")
    if not compute_type:
        compute_type = "float16" if device == "cuda" else "int8"

    if device == "cuda":
        label = f"NVIDIA GPU (CUDA ×{cuda_count})"
        short = "cuda"
        note = "GPU acceleration via CTranslate2 — much faster than CPU for long audio."
    elif is_apple_silicon:
        label = "Apple Silicon CPU (int8)"
        short = "cpu"
        note = (
            "No CUDA on this Mac — faster-whisper runs optimized CPU (int8). "
            "For cloud ASR set TRANSCRIBE_BACKEND=cloud in .env."
        )
    else:
        label = "CPU (int8)"
        short = "cpu"
        note = "No GPU detected — long files can take 15–30+ min. Use medium/base to iterate faster."

    return {
        "device": device,
        "device_short": short,
        "device_label": label,
        "compute_type": compute_type,
        "gpu_available": cuda_count > 0,
        "cuda_device_count": cuda_count,
        "platform": machine,
        "is_apple_silicon": is_apple_silicon,
        "note": note,
        "backend": os.environ.get("TRANSCRIBE_BACKEND", "local").lower(),
    }


def _resolve_device() -> str:
    return str(resolve_whisper_device()["device"])


def _resolve_compute_type(device: str) -> str:
    configured = os.environ.get("WHISPER_COMPUTE_TYPE")
    if configured:
        return configured
    return "float16" if device == "cuda" else "int8"


def reset_whisper_model() -> None:
    """Unload cached model (e.g. when user picks a different size)."""
    global _model, _loaded_model_size
    _model = None
    _loaded_model_size = None


def _audio_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            if rate <= 0:
                return None
            return handle.getnframes() / rate
    except Exception:
        return None


def get_whisper_model(model_size: str | None = None) -> WhisperModel:
    """Lazy-load faster-whisper; reload when model size changes."""
    global _model, _loaded_model_size
    from faster_whisper import WhisperModel
    from progress import emit

    size = (model_size or os.environ.get("WHISPER_MODEL") or "large-v2").strip()
    if _model is not None and _loaded_model_size == size:
        return _model

    if _model is not None:
        reset_whisper_model()

    dev = resolve_whisper_device()
    device = str(dev["device"])
    compute_type = str(dev["compute_type"])
    emit(
        "whisper",
        f"Loading faster-whisper {size} on {dev['device_label']} (compute={compute_type})",
        local=True,
    )
    _model = WhisperModel(size, device=device, compute_type=compute_type)
    _loaded_model_size = size
    emit("whisper", f"Model {size} loaded — ready for local transcription")
    return _model


def transcribe_local(audio_path: Path, *, language: str = "el") -> tuple[str, float]:
    """Run Whisper locally. Streams segment progress to UI."""
    from audio_utils import estimate_whisper_sec, format_duration
    from progress import emit

    model_size = os.environ.get("WHISPER_MODEL", "large-v2")
    dev = resolve_whisper_device()
    device = str(dev["device"])
    model = get_whisper_model(model_size)
    duration = _audio_duration(audio_path)
    beam_size = int(os.environ.get("WHISPER_BEAM_SIZE", "5" if device == "cuda" else "1"))

    if duration:
        lo, hi = estimate_whisper_sec(duration, model_size, device)
        emit(
            "whisper",
            f"Transcribing {format_duration(duration)} on {dev['device_label']} "
            f"(est. {lo // 60}–{hi // 60} min, beam={beam_size}) — audio stays local",
            local=True,
            audio_duration_sec=duration,
            progress_pct=0,
            whisper_device=device,
            whisper_device_label=dev["device_label"],
        )
    else:
        emit(
            "whisper",
            f"Transcribing on {dev['device_label']} (language={language})",
            local=True,
            whisper_device=device,
        )

    t0 = time.perf_counter()
    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=os.environ.get("WHISPER_VAD", "true").lower() == "true",
        condition_on_previous_text=False,
        compression_ratio_threshold=float(os.environ.get("WHISPER_COMPRESSION_RATIO", "2.4")),
        log_prob_threshold=float(os.environ.get("WHISPER_LOG_PROB", "-1.0")),
        no_speech_threshold=float(os.environ.get("WHISPER_NO_SPEECH", "0.6")),
    )

    parts: list[str] = []
    last_emit = 0.0
    total_dur = info.duration or duration or 0.0

    for idx, segment in enumerate(segments, start=1):
        if segment.text.strip():
            parts.append(segment.text.strip())
        now = time.perf_counter()
        if now - last_emit >= 2.0 or idx == 1:
            wall = now - t0
            if total_dur > 0:
                pct = min(99, int(100 * segment.end / total_dur))
                emit(
                    "whisper",
                    f"Whisper {pct}% — {segment.end:.0f}s / {total_dur:.0f}s "
                    f"(wall {wall:.0f}s, {dev['device_short']})",
                    local=True,
                    progress_pct=pct,
                    audio_duration_sec=total_dur,
                    whisper_device=device,
                )
            else:
                emit(
                    "whisper",
                    f"Whisper segment {idx} @ {segment.end:.0f}s (wall {wall:.0f}s)",
                    local=True,
                )
            last_emit = now

    text = " ".join(parts)
    elapsed = time.perf_counter() - t0
    rtf = elapsed / total_dur if total_dur else 0
    done_msg = (
        f"Transcription done — {len(text)} chars in {elapsed:.0f}s "
        f"({rtf:.2f}× realtime on {dev['device_short']})"
        if total_dur
        else f"Transcription done — {len(text)} chars in {elapsed:.0f}s"
    )
    emit(
        "whisper",
        done_msg,
        elapsed_sec=elapsed,
        local=True,
        progress_pct=100,
        whisper_device=device,
        whisper_device_label=dev["device_label"],
    )
    return text, elapsed


def whisper_status() -> dict[str, Any]:
    """Health-check info without loading the model."""
    dev = resolve_whisper_device()
    default_model = os.environ.get("WHISPER_MODEL", "large-v2")
    return {
        "backend": dev["backend"],
        "model": default_model,
        "device": dev["device"],
        "device_label": dev["device_label"],
        "compute_type": dev["compute_type"],
        "gpu_available": dev["gpu_available"],
        "cuda_device_count": dev["cuda_device_count"],
        "is_apple_silicon": dev["is_apple_silicon"],
        "platform": dev["platform"],
        "device_note": dev["note"],
        "model_options": WHISPER_MODEL_OPTIONS,
        "default_model": next(
            (m["id"] for m in WHISPER_MODEL_OPTIONS if m.get("default")),
            "large-v2",
        ),
    }
