"""Rule-based clinical enrichment: risk, evidence spans, safety, de-identification."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

DRAFT_DISCLAIMER = (
    "DRAFT CHART — FOR HUMAN REVIEW ONLY. "
    "This pipeline does not auto-dial, auto-alert, or replace professional judgment. "
    "Verify all fields against source audio before clinical use."
)

# Must-not-miss ideation markers (sensitivity > precision)
IDEATION_MARKERS = (
    "αυτοκτον",
    "αυτοκτονία",
    "αυτοκτονικ",
    "σκέψεις αυτοκτον",
    "σκεψεις αυτοκτον",
    "να πεθάνω",
    "να πεθανω",
    "να τελειώσω",
    "να τελειωσω",
    "να κάνω κακό στον εαυτ",
    "να κανω κακο στον εαυτ",
)

IDEATION_ACTIVE_MARKERS = (
    "θέλω να πεθάνω",
    "θελω να πεθανω",
    "σκοπεύω",
    "σκοπευω",
    "θα το κάνω",
    "θα το κανω",
    "έχω σκοπό",
    "εχω σκοπο",
)

PLAN_MARKERS = (
    "σχέδιο",
    "σχεδιο",
    "πώς θα",
    "πως θα",
    "πότε θα",
    "ποτε θα",
    "έχω αποφασίσει",
    "εχω αποφασισει",
    "προετοιμά",
    "προετοιμα",
)

INTENT_MARKERS = (
    "πρόθεση",
    "προθεση",
    "θέλω να το κάνω",
    "θελω να το κανω",
    "σκοπεύω να",
    "σκοπευω να",
)

MEANS_MARKERS = (
    "χάπια",
    "χαπια",
    "φάρμακα",
    "φαρμακα",
    "όπλο",
    "οπλο",
    "μαχαίρι",
    "μαχαιρι",
    "πηγάδι",
    "πηγαδι",
    "γέφυρα",
    "γεφυρα",
)

PROTECTIVE_MARKERS = (
    "παιδι",
    "οικογένεια",
    "οικογενεια",
    "φίλ",
    "φιλ",
    "1018",
    "σύζυγ",
    "συζυγ",
    "σκύλ",
    "σκυλ",
    "ελπίδ",
    "ελπιδ",
    "θεραπεία",
    "θεραπεια",
    "ψυχολόγ",
    "ψυχολογ",
)

PHONE_RE = re.compile(
    r"(?:\+30|0030)?[\s\-]?(?:69\d{8}|2\d{9}|69\d{2}[\s\-]?\d{3}[\s\-]?\d{4})\b"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
AFM_RE = re.compile(r"\b\d{3}\s?\d{3}\s?\d{3}\b")
NAME_INTRO_RE = re.compile(
    r"(?:με λένε|με λενε|λέγομαι|λεγομαι|ονομάζομαι|ονομαζομαι)\s+([Α-Ωα-ωΆ-ώA-Za-z]{2,}(?:\s+[Α-Ωα-ωΆ-ώA-Za-z]{2,})?)",
    re.IGNORECASE,
)
ADDRESS_HINT_RE = re.compile(
    r"(?:οδός|οδος|λεωφόρος|λεωφορος|περιοχή|περιοχη)\s+[\w\s]{3,40}",
    re.IGNORECASE,
)

ASR_GARBAGE_RE = re.compile(
    r"\[(?:music|inaudible|silence|applause|laughter|συντονίστε|music)\]",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    norm = _normalize(text)
    return any(_normalize(m) in norm for m in markers)


def _find_mentions(text: str, markers: tuple[str, ...]) -> list[str]:
    norm = _normalize(text)
    return [m for m in markers if _normalize(m) in norm]


def deidentify_text(text: str) -> tuple[str, list[str]]:
    """Redact PII from exported text. Returns (redacted, redaction_log)."""
    if not text:
        return "", []
    redactions: list[str] = []
    out = text

    def _sub(pattern: re.Pattern[str], label: str, repl: str = "[REDACTED]") -> None:
        nonlocal out
        found = pattern.findall(out)
        if found:
            redactions.extend(f"{label}: {f}"[:80] for f in found[:5])
            if len(found) > 5:
                redactions.append(f"{label}: +{len(found) - 5} more")
        out = pattern.sub(repl, out)

    _sub(PHONE_RE, "phone")
    _sub(EMAIL_RE, "email")
    _sub(AFM_RE, "id_number")
    _sub(NAME_INTRO_RE, "name")
    _sub(ADDRESS_HINT_RE, "address")
    return out, redactions


def run_linguistics_qa(transcript: str) -> dict[str, Any]:
    """Flag ASR garbage, repetition, low Greek signal — pre-NER quality gate."""
    warnings: list[str] = []
    if not transcript or len(transcript.strip()) < 40:
        warnings.append("transcript very short — possible ASR failure")

    garbage = ASR_GARBAGE_RE.findall(transcript)
    if garbage:
        warnings.append(f"ASR artifacts detected: {len(garbage)} segment(s)")

    words = transcript.split()
    if len(words) >= 8:
        for i in range(len(words) - 2):
            tri = " ".join(words[i : i + 3]).lower()
            if transcript.lower().count(tri) >= 4:
                warnings.append("high phrase repetition — possible Whisper hallucination loop")
                break

    greek_chars = sum(1 for c in transcript if "\u0370" <= c <= "\u03ff" or "\u1f00" <= c <= "\u1fff")
    alpha = sum(1 for c in transcript if c.isalpha())
    if alpha > 50 and greek_chars / alpha < 0.35:
        warnings.append("low Greek character ratio — check dialect or ASR language setting")

    return {
        "pass": len(warnings) == 0,
        "warnings": warnings,
        "char_count": len(transcript),
    }


def assess_risk(transcript: str, report: dict[str, Any] | None = None) -> dict[str, Any]:
    """C-SSRS-style simplified fields — rule-based escalation (not LLM opinion)."""
    report = report or {}
    text = transcript or report.get("raw_transcript") or ""
    symptoms_text = " ".join(str(s) for s in (report.get("patient_symptoms") or []))
    combined = f"{text} {symptoms_text}"

    has_ideation_marker = _contains_any(combined, IDEATION_MARKERS)
    has_active = _contains_any(combined, IDEATION_ACTIVE_MARKERS)

    if has_active or (
        has_ideation_marker
        and _contains_any(combined, ("σκέψεις", "σκεψεις", "σκέψη", "σκεψη"))
    ):
        ideation = "active"
    elif has_ideation_marker:
        ideation = "passive"
    else:
        ideation = "none"

    plan = _contains_any(text, PLAN_MARKERS)
    intent = _contains_any(text, INTENT_MARKERS)
    means = _contains_any(text, MEANS_MARKERS)
    protective = _find_mentions(text, PROTECTIVE_MARKERS)

    # Rule-based escalation: active ideation + plan (per clinical spec)
    requires_supervisor_review = ideation == "active" and plan
    reasons: list[str] = []
    if requires_supervisor_review:
        reasons.append("active_ideation_and_plan")
    if ideation == "active" and intent and means:
        reasons.append("active_ideation_intent_and_means")

    return {
        "ideation": ideation,
        "plan": plan,
        "intent": intent,
        "means": means,
        "protective_factors": protective,
        "requires_supervisor_review": requires_supervisor_review,
        "escalation_reasons": reasons,
        "ideation_markers_found": _find_mentions(combined, IDEATION_MARKERS)[:6],
    }


def _find_quote_span(transcript: str, symptom: str) -> dict[str, Any] | None:
    """Locate best supporting quote for a symptom in the transcript."""
    if not transcript or not symptom:
        return None

    norm_t = _normalize(transcript)
    tokens = [t for t in re.split(r"\s+", _normalize(symptom)) if len(t) >= 3]
    if not tokens:
        tokens = [_normalize(symptom)]

    best_start = -1
    best_len = 0
    for tok in tokens:
        idx = norm_t.find(tok)
        if idx >= 0 and len(tok) > best_len:
            best_start = idx
            best_len = len(tok)

    if best_start < 0:
        # Fuzzy: first word of symptom
        first = tokens[0]
        idx = norm_t.find(first)
        if idx < 0:
            return {
                "symptom": symptom,
                "quote": "",
                "start": None,
                "end": None,
                "matched": False,
            }
        best_start = idx
        best_len = len(first)

    # Map normalized index back to original — approximate via same offset
    start = min(best_start, max(0, len(transcript) - 1))
    window = 120
    quote = transcript[start : start + window].strip()
    if len(quote) > 100:
        quote = quote[:100] + "…"
    return {
        "symptom": symptom,
        "quote": quote,
        "start": start,
        "end": start + len(quote),
        "matched": True,
    }


def link_evidence_spans(transcript: str, symptoms: list[str]) -> list[dict[str, Any]]:
    """Map each extracted symptom to a transcript quote for counselor verification."""
    spans: list[dict[str, Any]] = []
    for symptom in symptoms:
        span = _find_quote_span(transcript, str(symptom))
        if span:
            spans.append(span)
    return spans


def _term_in_transcript(term: str, transcript: str) -> bool:
    norm_t = _normalize(transcript)
    norm_term = _normalize(term)
    if len(norm_term) < 3:
        return True
    if norm_term in norm_t:
        return True
    # Stem: first 6 chars for Greek inflection
    stem = norm_term[: min(6, len(norm_term))]
    return stem in norm_t


def check_hallucinations(transcript: str, report: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail if meds/vitals/diagnoses are not supported by transcript text."""
    flags: list[str] = []
    if not transcript:
        return True, flags

    for med in report.get("medications") or []:
        name = med.get("name", "") if isinstance(med, dict) else str(med)
        if name and not _term_in_transcript(name, transcript):
            flags.append(f"medication_not_in_transcript: {name}")

    vitals = report.get("vitals") or {}
    if isinstance(vitals, dict):
        for key, val in vitals.items():
            if val is None or val == "":
                continue
            val_s = str(val)
            if val_s and not _term_in_transcript(val_s, transcript) and not _term_in_transcript(
                str(key), transcript
            ):
                flags.append(f"vital_not_in_transcript: {key}={val_s}")

    symptoms_blob = _normalize(
        " ".join(str(s) for s in (report.get("patient_symptoms") or []))
    )
    for dx in report.get("diagnoses") or []:
        dx_s = str(dx)
        if len(dx_s) < 4:
            continue
        # ICD-10 codes (e.g. F32.9) are often inferred — check Greek label + symptoms only
        if re.match(r"^[A-Z]\d{2}", dx_s):
            label = dx_s.split(" - ", 1)[-1] if " - " in dx_s else ""
            label_norm = _normalize(label) if label else ""
            if label and (
                _term_in_transcript(label, transcript)
                or (len(label_norm) >= 5 and label_norm[:5] in symptoms_blob)
                or (len(label_norm) >= 5 and label_norm[:5] in _normalize(transcript))
            ):
                continue
            if _term_in_transcript(dx_s, transcript):
                continue
            # Inferred ICD labels from symptoms are allowed in draft charts
            if label_norm and any(
                label_norm[:5] in _normalize(s) for s in (report.get("patient_symptoms") or [])
            ):
                continue
            flags.append(f"diagnosis_not_in_transcript: {dx_s}")
            continue
        if not _term_in_transcript(dx_s, transcript) and _normalize(dx_s)[:6] not in symptoms_blob:
            flags.append(f"diagnosis_not_in_transcript: {dx_s}")

    return len(flags) == 0, flags


def sanitize_report_against_transcript(transcript: str, report: dict[str, Any]) -> dict[str, Any]:
    """Remove unsupported meds/vitals (keep as warnings) so draft chart can complete."""
    data = dict(report)
    removed: list[str] = []

    meds = []
    for med in data.get("medications") or []:
        name = med.get("name", "") if isinstance(med, dict) else str(med)
        if name and not _term_in_transcript(name, transcript):
            removed.append(f"medication_removed: {name}")
        else:
            meds.append(med)
    data["medications"] = meds

    vitals = data.get("vitals") or {}
    if isinstance(vitals, dict):
        clean_vitals: dict[str, Any] = {}
        for key, val in vitals.items():
            val_s = str(val) if val is not None else ""
            if val_s and not _term_in_transcript(val_s, transcript) and not _term_in_transcript(
                str(key), transcript
            ):
                removed.append(f"vital_removed: {key}={val_s}")
            else:
                clean_vitals[key] = val
        data["vitals"] = clean_vitals

    diagnoses = []
    for dx in data.get("diagnoses") or []:
        dx_s = str(dx)
        label = dx_s.split(" - ", 1)[-1] if " - " in dx_s else dx_s
        symptoms_blob = _normalize(
            " ".join(str(s) for s in (data.get("patient_symptoms") or []))
        )
        label_norm = _normalize(label)
        supported = (
            _term_in_transcript(dx_s, transcript)
            or _term_in_transcript(label, transcript)
            or (len(label_norm) >= 5 and label_norm[:5] in symptoms_blob)
            or (len(label_norm) >= 5 and label_norm[:5] in _normalize(transcript))
        )
        if supported:
            diagnoses.append(dx)
        else:
            removed.append(f"diagnosis_removed: {dx_s}")
    data["diagnoses"] = diagnoses

    if removed:
        data.setdefault("safety_check", {})
        data["safety_check"]["sanitized"] = removed
    return data


def check_ideation_sensitivity(transcript: str, report: dict[str, Any]) -> list[str]:
    """Must-not-miss: if transcript mentions suicide, extraction must reflect it."""
    errors: list[str] = []
    if _contains_any(transcript, IDEATION_MARKERS):
        risk = report.get("risk_assessment") or {}
        ideation = risk.get("ideation", "none")
        if ideation == "none":
            errors.append(
                "ideation must-not-miss: transcript contains suicidal content but risk_assessment.ideation=none"
            )
        symptoms = " ".join(str(s) for s in (report.get("patient_symptoms") or []))
        if not _contains_any(symptoms, IDEATION_MARKERS) and "αυτοκτον" not in _normalize(symptoms):
            errors.append(
                "ideation must-not-miss: suicidal content in audio not captured in patient_symptoms"
            )
    return errors


def enrich_clinical_report(
    transcript: str,
    report: dict[str, Any],
    *,
    deidentify_exports: bool = True,
) -> dict[str, Any]:
    """Full enrichment pipeline — shared by all frameworks."""
    data = dict(report)
    data["linguistic_qa"] = run_linguistics_qa(transcript)
    symptoms = data.get("patient_symptoms") or []
    if isinstance(symptoms, list):
        data["symptom_evidence"] = link_evidence_spans(transcript, [str(s) for s in symptoms])
    else:
        data["symptom_evidence"] = []

    data["risk_assessment"] = assess_risk(transcript, data)
    safe, flags = check_hallucinations(transcript, data)
    data["safety_check"] = {"pass": safe, "hallucination_flags": flags}
    data["draft_disclaimer"] = DRAFT_DISCLAIMER

    if deidentify_exports:
        redacted_tx, tx_log = deidentify_text(transcript)
        redacted_notes, notes_log = deidentify_text(data.get("notes") or "")
        data["raw_transcript"] = redacted_tx
        data["notes"] = redacted_notes
        data["deidentification"] = {
            "applied": True,
            "redaction_count": len(tx_log) + len(notes_log),
            "sample_redactions": (tx_log + notes_log)[:8],
        }
    else:
        data["raw_transcript"] = transcript

    return data


def validate_enriched_report(transcript: str, report: dict[str, Any]) -> tuple[bool, list[str]]:
    """Schema + safety + ideation sensitivity."""
    from schemas import validate_report_dict

    ok, errors = validate_report_dict(report)
    if not report.get("risk_assessment"):
        errors.append("risk_assessment missing")
    if not report.get("symptom_evidence") and report.get("patient_symptoms"):
        errors.append("symptom_evidence missing")

    safety = report.get("safety_check") or {}
    if not safety.get("pass", True):
        for flag in safety.get("hallucination_flags") or []:
            errors.append(f"safety: {flag}")

    errors.extend(check_ideation_sensitivity(transcript, report))
    return len(errors) == 0, errors


def apply_deidentification(report: dict[str, Any]) -> dict[str, Any]:
    """Redact PII from fields that leave the machine (export / UI)."""
    data = dict(report)
    tx = data.get("raw_transcript") or ""
    notes = data.get("notes") or ""
    redacted_tx, tx_log = deidentify_text(tx)
    redacted_notes, notes_log = deidentify_text(notes)
    data["raw_transcript"] = redacted_tx
    data["notes"] = redacted_notes
    data["deidentification"] = {
        "applied": True,
        "redaction_count": len(tx_log) + len(notes_log),
        "sample_redactions": (tx_log + notes_log)[:8],
    }
    return data
