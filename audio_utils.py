"""Audio metadata helpers."""

from __future__ import annotations

import wave
from pathlib import Path


def audio_duration_sec(path: Path) -> float | None:
    """Return duration in seconds for WAV, or None if unreadable."""
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            if rate <= 0:
                return None
            return handle.getnframes() / rate
    except Exception:
        return None


def format_duration(sec: float | None) -> str:
    if sec is None:
        return "unknown length"
    m, s = divmod(int(sec), 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}h {m}m {s}s"
    return f"{m}m {s}s"


_CPU_FACTORS: dict[str, tuple[float, float]] = {
    "tiny": (0.12, 0.28),
    "base": (0.22, 0.5),
    "small": (0.35, 0.75),
    "medium": (0.65, 1.4),
    "large-v2": (0.85, 1.9),
    "large-v3": (0.85, 1.9),
    "large": (0.85, 1.9),
}

_GPU_FACTORS: dict[str, tuple[float, float]] = {
    "tiny": (0.01, 0.03),
    "base": (0.02, 0.05),
    "small": (0.03, 0.08),
    "medium": (0.05, 0.12),
    "large-v2": (0.08, 0.18),
    "large-v3": (0.08, 0.18),
    "large": (0.08, 0.18),
}


def estimate_whisper_sec(
    audio_sec: float,
    model: str = "base",
    device: str = "cpu",
) -> tuple[int, int]:
    """Rough transcribe wall-time range (seconds) for CPU int8 or CUDA float16."""
    table = _GPU_FACTORS if device == "cuda" else _CPU_FACTORS
    lo_f, hi_f = table.get(model, (0.3, 0.7) if device == "cpu" else (0.05, 0.15))
    return max(1, int(audio_sec * lo_f)), max(2, int(audio_sec * hi_f))


def estimate_whisper_cpu_sec(audio_sec: float, model: str = "base") -> tuple[int, int]:
    """Backward-compatible CPU-only estimate."""
    return estimate_whisper_sec(audio_sec, model, "cpu")
