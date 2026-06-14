"""Shared tools: local Whisper transcription + OpenAI Greek medical NER + validation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from dotenv import load_dotenv

load_dotenv(override=True)

from schemas import MedicalReport, validate_report_dict

WHISPER_EXTENSIONS = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm", ".ogg", ".oga", ".amr"}

# One transcript per normalized audio path per server process (3 pipelines → 1 local run).
_transcript_cache: dict[str, tuple[str, float]] = {}


def get_openai_client() -> OpenAI:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Export it or put it in webapp/.env"
        )
    return OpenAI(api_key=key)


def preprocess_audio(source: Path, work_dir: Path) -> tuple[Path, list[str]]:
    """Normalize audio for Whisper. AutoGen path uses this aggressively."""
    from audio_utils import audio_duration_sec, format_duration
    from progress import emit

    emit("preprocess", f"Normalizing {source.name} ({source.stat().st_size // 1024} KB)")
    dur = audio_duration_sec(source)
    if dur:
        emit("preprocess", f"Audio duration: {format_duration(dur)}", audio_duration_sec=dur)
    logs: list[str] = []
    work_dir.mkdir(parents=True, exist_ok=True)
    suffix = source.suffix.lower()

    if suffix not in WHISPER_EXTENSIONS and suffix:
        logs.append(f"unusual extension {suffix}; attempting ffmpeg convert")

    target = work_dir / f"normalized{suffix if suffix else '.mp3'}"
    if suffix in {".mp3", ".wav", ".m4a", ".webm"} and source.stat().st_size < 25 * 1024 * 1024:
        shutil.copy2(source, target)
        logs.append(f"copied as {target.name}")
        emit("preprocess", f"Ready: {target.name}", logs=logs)
        return target, logs

    mp3_target = work_dir / "normalized.mp3"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(source),
                "-ac", "1", "-ar", "16000",
                str(mp3_target),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        logs.append("ffmpeg: converted to mono 16kHz mp3")
        emit("preprocess", "ffmpeg → mono 16 kHz MP3", logs=logs)
        return mp3_target, logs
    except FileNotFoundError:
        logs.append("ffmpeg not installed — using original file (install ffmpeg for .amr/.ogg fixes)")
        shutil.copy2(source, target)
        return target, logs
    except subprocess.CalledProcessError as exc:
        logs.append(f"ffmpeg failed: {exc.stderr.decode()[:200] if exc.stderr else exc}")
        shutil.copy2(source, target)
        return target, logs


def transcribe_greek_cloud(audio_path: Path) -> tuple[str, float]:
    """Cloud Whisper API — opt-in only (TRANSCRIBE_BACKEND=cloud). Sends audio off-device."""
    from progress import emit

    emit("whisper", "Cloud Whisper API (audio sent off-device)", backend="cloud")
    client = get_openai_client()
    t0 = time.perf_counter()
    with audio_path.open("rb") as handle:
        result = client.audio.transcriptions.create(
            model="whisper-1",
            file=handle,
            language="el",
            response_format="text",
        )
    elapsed = time.perf_counter() - t0
    text = result if isinstance(result, str) else str(result)
    emit("whisper", f"Transcription done — {len(text.strip())} chars", elapsed_sec=elapsed)
    return text.strip(), elapsed


def transcribe_greek_local(audio_path: Path) -> tuple[str, float]:
    """Local faster-whisper — audio stays on this machine."""
    from local_whisper import transcribe_local

    return transcribe_local(audio_path, language="el")


def transcribe_greek(audio_path: Path) -> tuple[str, float]:
    """Greek clinical audio → Greek text. Uses frozen session transcript when available."""
    from progress import emit, get_upload_key
    from transcript_store import get_active_frozen

    frozen = get_active_frozen()
    if frozen and frozen.get("text"):
        text = str(frozen["text"])
        elapsed = float(frozen.get("elapsed_sec", 0))
        emit(
            "whisper",
            f"Cache hit — frozen transcript ({len(text)} chars, model={frozen.get('whisper_model', '?')})",
            cached=True,
        )
        return text, elapsed

    cache_key = get_upload_key() or str(audio_path.resolve())
    if cache_key in _transcript_cache:
        text, elapsed = _transcript_cache[cache_key]
        emit("whisper", f"Cache hit — reusing transcript ({len(text)} chars, skip re-transcribe)", cached=True)
        return text, elapsed

    backend = os.environ.get("TRANSCRIBE_BACKEND", "local").lower()
    if backend == "cloud":
        result = transcribe_greek_cloud(audio_path)
    else:
        result = transcribe_greek_local(audio_path)

    _transcript_cache[cache_key] = result
    return result


def extract_medical_entities(
    transcript: str,
    *,
    extra_instruction: str = "",
) -> tuple[dict[str, Any], float]:
    """GPT structured extraction — Greek medical NER."""
    from progress import emit

    emit("ner", f"GPT-4o-mini extraction ({len(transcript)} chars of Greek text)")
    client = get_openai_client()
    system = (
        "You are a Greek clinical informatics assistant for Greek helpline / crisis-line audio. "
        "Extract structured data from Greek medical transcripts. "
        "CRITICAL: If suicidal ideation, self-harm, or αυτοκτονία is mentioned, "
        "you MUST include it in patient_symptoms — never omit crisis content. "
        "Respond with JSON only, no markdown fences. Keys: "
        "patient_symptoms (list of strings in Greek), "
        "vitals (object, e.g. temperature_c, bp), "
        "diagnoses (list), "
        "medications (list of {name, dosage}), "
        "notes (string in Greek, factual only — no treatment orders). "
        f"{extra_instruction}"
    )
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": transcript},
        ],
    )
    elapsed = time.perf_counter() - t0
    raw = response.choices[0].message.content or "{}"
    data = json.loads(raw)
    data["raw_transcript"] = transcript
    symptoms = len(data.get("patient_symptoms") or [])
    emit("ner", f"JSON received — {symptoms} symptoms", elapsed_sec=elapsed)
    return data, elapsed


def format_markdown_report(data: dict[str, Any]) -> str:
    report = MedicalReport.model_validate(data)
    disclaimer = data.get("draft_disclaimer") or (
        "DRAFT — for human review only. No auto-dial or auto-alert."
    )
    lines = [
        "# Greek Clinical Report (DRAFT)",
        "",
        f"> {disclaimer}",
        "",
    ]
    risk = data.get("risk_assessment") or {}
    if risk:
        lines.extend([
            "## Risk assessment (rule-based)",
            "",
            f"- **Ideation:** {risk.get('ideation', 'none')}",
            f"- **Plan:** {risk.get('plan', False)}",
            f"- **Intent:** {risk.get('intent', False)}",
            f"- **Means:** {risk.get('means', False)}",
            f"- **Supervisor review required:** {risk.get('requires_supervisor_review', False)}",
        ])
        if risk.get("protective_factors"):
            lines.append(f"- **Protective factors:** {', '.join(risk['protective_factors'])}")
        if risk.get("escalation_reasons"):
            lines.append(f"- **Escalation reasons:** {', '.join(risk['escalation_reasons'])}")
        lines.append("")

    lines.extend(["## Transcript (de-identified)", "", report.raw_transcript, "", "## Symptoms"])
    evidence = {e.get("symptom"): e for e in (data.get("symptom_evidence") or []) if isinstance(e, dict)}
    for s in report.patient_symptoms:
        ev = evidence.get(s) or {}
        quote = ev.get("quote", "")
        if quote:
            lines.append(f"- {s} — _\"{quote}\"_")
        else:
            lines.append(f"- {s}")

    lines.extend(["", "## Vitals"])
    for k, v in report.vitals.items():
        lines.append(f"- **{k}**: {v}")
    lines.extend(["", "## Diagnoses"])
    lines.extend(f"- {d}" for d in report.diagnoses)
    lines.extend(["", "## Medications"])
    for med in report.medications:
        lines.append(f"- {med.name} — {med.dosage}")
    if report.notes:
        lines.extend(["", "## Notes", report.notes])

    safety = data.get("safety_check") or {}
    if safety.get("hallucination_flags"):
        lines.extend(["", "## Safety flags"])
        lines.extend(f"- {f}" for f in safety["hallucination_flags"])

    lqa = data.get("linguistic_qa") or {}
    if lqa.get("warnings"):
        lines.extend(["", "## Linguistic QA warnings"])
        lines.extend(f"- {w}" for w in lqa["warnings"])

    return "\n".join(lines)


def finalize_clinical_report(transcript: str, data: dict[str, Any]) -> dict[str, Any]:
    """Enrich + de-identify exports — call after NER in every pipeline."""
    from clinical_enrichment import (
        apply_deidentification,
        enrich_clinical_report,
        sanitize_report_against_transcript,
    )

    data = sanitize_report_against_transcript(transcript, data)
    enriched = enrich_clinical_report(transcript, data, deidentify_exports=False)
    enriched["raw_transcript"] = transcript
    return apply_deidentification(enriched)


def validate_clinical(transcript: str, data: dict[str, Any]) -> tuple[bool, list[str]]:
    from clinical_enrichment import validate_enriched_report

    return validate_enriched_report(transcript, data)
