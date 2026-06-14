"""CrewAI role-playing medical board — translator, informatician, chief editor."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from crewai import Agent, Crew, Process, Task
from langchain_openai import ChatOpenAI

from pipeline_result import PipelineResult

from utils import (
    finalize_clinical_report,
    format_markdown_report,
    preprocess_audio,
    transcribe_greek,
    validate_clinical,
)


def run_crewai_pipeline(audio_path: Path, work_dir: Path) -> PipelineResult:
    from progress import emit

    t0 = time.perf_counter()
    out = PipelineResult(framework="crewai")
    trace: list[str] = []
    emit("pipeline", "CrewAI: translator → informatician → risk officer → editor + rule-based enrichment")

    normalized, logs = preprocess_audio(audio_path, work_dir / "audio")
    trace.append(f"preprocess: {logs}")
    try:
        transcript, whisper_sec = transcribe_greek(normalized)
    except Exception as exc:
        out.success = False
        out.errors.append(str(exc))
        out.trace = trace + [f"whisper error: {exc}"]
        out.elapsed_sec = time.perf_counter() - t0
        return out
    trace.append(f"whisper: {whisper_sec:.2f}s, {len(transcript)} chars")
    out.transcript = transcript

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    translator = Agent(
        role="Greek Medical Translator",
        goal="Capture exact Greek medical terminology and idioms from clinical transcripts.",
        backstory=(
            "Native Greek clinical linguist. You preserve medical terms precisely "
            "and flag ambiguous phrases."
        ),
        llm=llm,
        verbose=False,
    )
    informatician = Agent(
        role="Clinical Informatician",
        goal="Extract structured clinical data and ICD-10-aligned diagnoses from Greek text.",
        backstory=(
            "Hospital informatics specialist. You output strict JSON with symptoms, "
            "vitals, diagnoses, medications."
        ),
        llm=llm,
        verbose=False,
    )
    risk_officer = Agent(
        role="Clinical Risk Documentation Officer",
        goal=(
            "Ensure suicidal ideation and crisis content appear in patient_symptoms if present. "
            "Never invent medications or vitals not spoken in the transcript."
        ),
        backstory=(
            "Crisis-line documentation specialist. Sensitivity over precision for ideation. "
            "Factual notes only — no treatment orders."
        ),
        llm=llm,
        verbose=False,
    )
    editor = Agent(
        role="Medical Chief Editor",
        goal="Produce a polished Greek clinical report in JSON plus markdown summary.",
        backstory=(
            "Chief editor for Greek hospital discharge summaries. "
            "Professional tone, no missing required fields."
        ),
        llm=llm,
        verbose=False,
    )

    task_translate = Task(
        description=(
            f"Review this Greek clinical transcript for accuracy and medical terminology:\n\n"
            f"{transcript}\n\n"
            "List key medical terms and confirm the transcript is usable."
        ),
        expected_output="Bulleted list of Greek medical terms and confirmation.",
        agent=translator,
    )
    task_extract = Task(
        description=(
            "Using the transcript and translator notes, output JSON ONLY with keys: "
            "patient_symptoms (non-empty list, Greek), vitals (object), "
            "diagnoses (list), medications (list of {name, dosage}), notes (Greek string). "
            "If suicidal ideation or αυτοκτονία is mentioned, it MUST appear in patient_symptoms. "
            f"Transcript:\n{transcript}"
        ),
        expected_output="Valid JSON clinical object with non-empty patient_symptoms.",
        agent=informatician,
        context=[task_translate],
    )
    task_risk = Task(
        description=(
            "Review the JSON from the informatician against the transcript. "
            "Confirm crisis/suicidal content is captured in patient_symptoms. "
            "Remove any medications or vitals not explicitly mentioned in the transcript. "
            f"Transcript:\n{transcript}"
        ),
        expected_output="Validated JSON — crisis terms preserved, no hallucinated meds/vitals.",
        agent=risk_officer,
        context=[task_extract],
    )
    task_edit = Task(
        description=(
            "Finalize the clinical JSON. Ensure patient_symptoms is non-empty. "
            "Return ONLY valid JSON, same schema, improved clarity."
        ),
        expected_output="Final JSON clinical report.",
        agent=editor,
        context=[task_risk],
    )

    crew = Crew(
        agents=[translator, informatician, risk_officer, editor],
        tasks=[task_translate, task_extract, task_risk, task_edit],
        process=Process.sequential,
        verbose=False,
    )

    trace.append("crew: kickoff sequential (translator → informatician → editor)")
    emit("crew", "Kickoff — agent 1/3 Greek Medical Translator reviewing terminology")
    try:
        raw = crew.kickoff()
        trace.append("crew: kickoff complete")
        emit("crew", "All 3 agents finished — parsing final JSON output")
    except Exception as exc:
        out.success = False
        out.errors.append(str(exc))
        out.trace = trace
        out.elapsed_sec = time.perf_counter() - t0
        return out

    raw_text = str(raw)
    try:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        data = json.loads(raw_text[start:end]) if start >= 0 else {}
    except json.JSONDecodeError:
        data = {}
        out.errors.append("crew output was not valid JSON")

    data = finalize_clinical_report(transcript, data)
    emit(
        "risk",
        f"Rule-based enrichment — ideation={data.get('risk_assessment', {}).get('ideation')} "
        f"supervisor_review={data.get('risk_assessment', {}).get('requires_supervisor_review')}",
    )
    out.report_json = data
    ok, val_errors = validate_clinical(transcript, data)
    out.success = ok and bool(data.get("patient_symptoms"))
    out.errors.extend(val_errors)
    out.markdown = format_markdown_report(data) if data.get("patient_symptoms") else raw_text
    out.trace = trace
    out.elapsed_sec = time.perf_counter() - t0
    emit("pipeline", f"CrewAI complete — success={out.success}")
    return out
