"""AutoGen v0.4-style actor pipeline — autonomous audio fix + fault isolation."""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

from pipeline_result import PipelineResult

from runtime.actor_runtime import Actor, Message, Runtime

from utils import (
    extract_medical_entities,
    finalize_clinical_report,
    format_markdown_report,
    preprocess_audio,
    transcribe_greek,
    validate_clinical,
)


class DataEngineerAgent(Actor):
    """Preprocesses audio, transcribes, retries with ffmpeg on failure."""

    def __init__(self, name: str, audio_path: Path, work_dir: Path) -> None:
        super().__init__(name)
        self.audio_path = audio_path
        self.work_dir = work_dir
        self.transcript = ""
        self.preprocess_logs: list[str] = []
        self.fix_attempts = 0

    def receive(self, message: Message, runtime: Runtime) -> None:
        if message.topic != "process_audio":
            return
        clinical = message.body.get("clinical_reviewer", "clinical_reviewer")
        try:
            normalized, logs = preprocess_audio(self.audio_path, self.work_dir)
            self.preprocess_logs.extend(logs)
            self.transcript, _ = transcribe_greek(normalized)
            runtime.send(
                self.name, clinical, "transcript_ready",
                {"transcript": self.transcript, "logs": self.preprocess_logs},
            )
        except Exception as first_error:
            self.fix_attempts += 1
            runtime.trace.append(f"[data_engineer] first pass failed: {first_error}")
            try:
                normalized, logs = preprocess_audio(
                    self.audio_path, self.work_dir / "retry"
                )
                self.preprocess_logs.extend(logs + ["retry after transcription error"])
                self.transcript, _ = transcribe_greek(normalized)
                runtime.send(
                    self.name, clinical, "transcript_ready",
                    {
                        "transcript": self.transcript,
                        "logs": self.preprocess_logs,
                        "recovered": True,
                    },
                )
            except Exception as second_error:
                runtime.send(
                    self.name, "orchestrator", "transcript_failed",
                    {"error": str(second_error), "trace": traceback.format_exc()[:500]},
                )


class ClinicalReviewerAgent(Actor):
    """NER extraction — passes to rule-based risk assessor."""

    def __init__(self, name: str, risk_assessor: str) -> None:
        super().__init__(name)
        self.risk_assessor = risk_assessor
        self.done = False

    def receive(self, message: Message, runtime: Runtime) -> None:
        if message.topic == "transcript_ready":
            transcript = message.body["transcript"]
            try:
                data, _ = extract_medical_entities(
                    transcript,
                    extra_instruction="AutoGen clinical reviewer: include clinical tone in notes.",
                )
                runtime.send(
                    self.name,
                    self.risk_assessor,
                    "ner_done",
                    {"transcript": transcript, "report": data},
                )
            except Exception as exc:
                runtime.send(
                    self.name, "orchestrator", "pipeline_failed",
                    {"error": str(exc)},
                )
        elif message.topic == "transcript_failed":
            runtime.send(
                self.name, "orchestrator", "pipeline_failed",
                {"error": message.body.get("error", "unknown")},
            )


class RiskAssessorAgent(Actor):
    """Rule-based enrichment — evidence, risk, safety, de-identification (no LLM)."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.report: dict[str, Any] = {}

    def receive(self, message: Message, runtime: Runtime) -> None:
        if message.topic != "ner_done":
            return
        transcript = message.body["transcript"]
        raw_report = message.body["report"]
        try:
            enriched = finalize_clinical_report(transcript, raw_report)
            ok, errors = validate_clinical(transcript, enriched)
            if not ok:
                runtime.trace.append(f"[risk_assessor] validation failed: {errors}")
                fixed, _ = extract_medical_entities(
                    transcript,
                    extra_instruction=f"Fix validation errors: {errors}",
                )
                enriched = finalize_clinical_report(transcript, fixed)
                ok, errors = validate_clinical(transcript, enriched)
            self.report = enriched
            runtime.trace.append(
                f"[risk_assessor] ideation={enriched.get('risk_assessment', {}).get('ideation')} "
                f"supervisor={enriched.get('risk_assessment', {}).get('requires_supervisor_review')}"
            )
            runtime.send(
                self.name,
                "orchestrator",
                "pipeline_done",
                {"report": enriched, "validation_ok": ok, "errors": errors},
            )
        except Exception as exc:
            runtime.send(
                self.name, "orchestrator", "pipeline_failed",
                {"error": str(exc)},
            )


class OrchestratorAgent(Actor):
    def __init__(self, name: str, data_engineer: str) -> None:
        super().__init__(name)
        self.data_engineer = data_engineer
        self.result: dict[str, Any] | None = None
        self.validation_errors: list[str] = []
        self.failed = False

    def receive(self, message: Message, runtime: Runtime) -> None:
        if message.topic == "start":
            runtime.send(self.name, self.data_engineer, "process_audio", {})
        elif message.topic == "pipeline_done":
            self.result = message.body["report"]
            self.validation_errors = message.body.get("errors") or []
        elif message.topic in ("pipeline_failed", "transcript_failed"):
            self.failed = True
            self.result = {"error": message.body.get("error", "unknown")}


def run_autogen_pipeline(audio_path: Path, work_dir: Path) -> PipelineResult:
    from progress import emit

    t0 = time.perf_counter()
    result = PipelineResult(framework="autogen")
    emit(
        "pipeline",
        "AutoGen: orchestrator → data_engineer → clinical_reviewer → risk_assessor (rule-based)",
    )
    runtime = Runtime()
    data = DataEngineerAgent("data_engineer", audio_path, work_dir / "audio")
    clinical = ClinicalReviewerAgent("clinical_reviewer", risk_assessor="risk_assessor")
    risk = RiskAssessorAgent("risk_assessor")
    orch = OrchestratorAgent("orchestrator", data_engineer="data_engineer")
    runtime.register(data)
    runtime.register(clinical)
    runtime.register(risk)
    runtime.register(orch)

    runtime.send("__user__", "orchestrator", "start", {})
    runtime.run_until_idle()

    for line in runtime.trace:
        emit("actor", line)

    result.trace = runtime.trace.copy()
    result.fix_attempts = data.fix_attempts
    result.elapsed_sec = time.perf_counter() - t0

    if orch.failed or not risk.report:
        result.success = False
        result.transcript = data.transcript
        emit("pipeline", f"AutoGen failed — {orch.result.get('error', 'unknown') if orch.result else 'no result'}")
        result.errors.append(orch.result.get("error", "pipeline failed") if orch.result else "no result")
        for msg, reason in runtime.dead_letters:
            result.errors.append(f"DLQ: {reason}")
        return result

    result.transcript = data.transcript
    result.report_json = risk.report
    ok, val_errors = validate_clinical(data.transcript, risk.report)
    result.success = ok
    result.errors.extend(val_errors)
    result.markdown = format_markdown_report(risk.report)
    emit("pipeline", f"AutoGen complete — success={result.success}, fix_attempts={result.fix_attempts}")
    return result
