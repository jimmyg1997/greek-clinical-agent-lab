"""Shared clinical report schema for all three pipelines."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Medication(BaseModel):
    name: str = ""
    dosage: str = ""


class SymptomEvidence(BaseModel):
    symptom: str = ""
    quote: str = ""
    start: int | None = None
    end: int | None = None
    matched: bool = False


class RiskAssessment(BaseModel):
    ideation: Literal["none", "passive", "active"] = "none"
    plan: bool = False
    intent: bool = False
    means: bool = False
    protective_factors: list[str] = Field(default_factory=list)
    requires_supervisor_review: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)


class MedicalReport(BaseModel):
    """Strict clinical JSON — LangGraph validator enforces this shape."""

    patient_symptoms: list[str] = Field(default_factory=list)
    vitals: dict[str, Any] = Field(default_factory=dict)
    diagnoses: list[str] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    notes: str = ""
    raw_transcript: str = ""
    symptom_evidence: list[SymptomEvidence] = Field(default_factory=list)
    risk_assessment: RiskAssessment | None = None
    linguistic_qa: dict[str, Any] = Field(default_factory=dict)
    safety_check: dict[str, Any] = Field(default_factory=dict)
    draft_disclaimer: str = ""


REQUIRED_FIELDS = ("patient_symptoms",)


def validate_report_dict(data: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    symptoms = data.get("patient_symptoms")
    if not symptoms or not isinstance(symptoms, list) or len(symptoms) == 0:
        errors.append("patient_symptoms must be a non-empty list")
    if not isinstance(data.get("vitals", {}), dict):
        errors.append("vitals must be an object")
    if not isinstance(data.get("diagnoses", []), list):
        errors.append("diagnoses must be a list")
    meds = data.get("medications", [])
    if meds is not None and not isinstance(meds, list):
        errors.append("medications must be a list")
    risk = data.get("risk_assessment")
    if risk is not None:
        ideation = risk.get("ideation") if isinstance(risk, dict) else None
        if ideation not in ("none", "passive", "active", None):
            errors.append("risk_assessment.ideation must be none|passive|active")
    try:
        MedicalReport.model_validate({**data, "raw_transcript": data.get("raw_transcript", "")})
    except Exception as exc:
        errors.append(f"schema: {exc}")
    return len(errors) == 0, errors
