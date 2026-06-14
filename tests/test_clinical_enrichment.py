"""Unit tests for rule-based clinical enrichment."""

from __future__ import annotations

from clinical_enrichment import (
    apply_deidentification,
    assess_risk,
    check_hallucinations,
    check_ideation_sensitivity,
    deidentify_text,
    enrich_clinical_report,
    link_evidence_spans,
    validate_enriched_report,
)


def test_deidentify_phone() -> None:
    text = "Καλέστε με στο 6912345678 αύριο."
    redacted, log = deidentify_text(text)
    assert "6912345678" not in redacted
    assert "[REDACTED]" in redacted
    assert log


def test_assess_risk_active_ideation_and_plan() -> None:
    transcript = "Έχω σκέψεις αυτοκτονίας και έχω αποφασίσει πώς θα το κάνω."
    risk = assess_risk(transcript, {"patient_symptoms": ["σκέψεις αυτοκτονίας"]})
    assert risk["ideation"] in ("active", "passive")
    assert risk["plan"] is True
    assert risk["requires_supervisor_review"] is True


def test_link_evidence_finds_quote() -> None:
    transcript = "Η ασθενής αναφέρει κατάθλιψη και σκέψεις αυτοκτονίας."
    spans = link_evidence_spans(transcript, ["κατάθλιψη", "σκέψεις αυτοκτονίας"])
    assert len(spans) == 2
    assert any(s["matched"] for s in spans)


def test_hallucination_detects_fake_medication() -> None:
    transcript = "Δεν παίρνω φάρμακα."
    report = {
        "patient_symptoms": ["λύπη"],
        "medications": [{"name": "Sertraline", "dosage": "50mg"}],
        "vitals": {},
        "diagnoses": [],
    }
    ok, flags = check_hallucinations(transcript, report)
    assert ok is False
    assert any("medication" in f for f in flags)


def test_ideation_must_not_miss() -> None:
    transcript = "Έχω σκέψεις αυτοκτονίας."
    report = {
        "patient_symptoms": ["λύπη"],
        "risk_assessment": {"ideation": "none"},
    }
    errors = check_ideation_sensitivity(transcript, report)
    assert errors


def test_enrich_and_validate_round_trip() -> None:
    transcript = "Έχω σκέψεις αυτοκτονίας και αισθάνομαι κατάθλιψη."
    raw = {
        "patient_symptoms": ["σκέψεις αυτοκτονίας", "κατάθλιψη"],
        "vitals": {},
        "diagnoses": [],
        "medications": [],
        "notes": "Κλήση 6911111111",
    }
    enriched = enrich_clinical_report(transcript, raw, deidentify_exports=False)
    enriched = apply_deidentification({**enriched, "raw_transcript": transcript})
    ok, errors = validate_enriched_report(transcript, enriched)
    assert enriched["risk_assessment"]["ideation"] != "none"
    assert "6911111111" not in enriched.get("notes", "")
    assert ok, errors
