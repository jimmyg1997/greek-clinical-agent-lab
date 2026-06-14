"""WER + clinical entity overlap vs gold reference."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from gold_lookup import gold_status_for_upload, load_reference_text, write_gold_candidate

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def tokenize_for_wer(text: str) -> list[str]:
    if not text:
        return []
    text = _strip_accents(str(text).lower())
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text.split() if text else []


def levenshtein(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, start=1):
        curr = [i]
        for j, hw in enumerate(hyp, start=1):
            cost = 0 if rw == hw else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer(reference: str, hypothesis: str) -> dict[str, Any]:
    ref_tokens = tokenize_for_wer(reference)
    hyp_tokens = tokenize_for_wer(hypothesis)
    errors = levenshtein(ref_tokens, hyp_tokens)
    ref_len = len(ref_tokens)
    wer = float(errors) / ref_len if ref_len else (0.0 if not hyp_tokens else 1.0)
    return {
        "wer": round(wer, 4),
        "errors": errors,
        "ref_words": ref_len,
        "hyp_words": len(hyp_tokens),
    }


CLINICAL_TERMS = (
    "κατάθλιψη",
    "αυτοκτον",
    "άγχος",
    "αγχος",
    "πανικό",
    "φαρμακ",
    "διαταραχ",
    "αυτοκτονικ",
    "σκέψ",
    "σκεψ",
    "λύπη",
    "λυπη",
    "αυτοπληγ",
    "αυτοτραυματισμ",
    "ψυχοθεραπ",
    "αντιδραπ",
)


def _normalize_term(term: str) -> str:
    return _strip_accents(term.lower().strip())


def extract_clinical_terms(text: str) -> set[str]:
    lowered = _normalize_term(text)
    found: set[str] = set()
    for term in CLINICAL_TERMS:
        if term in lowered:
            found.add(term)
    return found


def entity_f1(reference: str, report: dict[str, Any]) -> dict[str, Any]:
    """Soft entity F1: clinical terms in gold vs symptoms/diagnoses from NER."""
    gold_terms = extract_clinical_terms(reference)
    hyp_parts: list[str] = []
    for key in ("patient_symptoms", "diagnoses", "notes"):
        val = report.get(key)
        if isinstance(val, list):
            hyp_parts.extend(str(v) for v in val)
        elif isinstance(val, str):
            hyp_parts.append(val)
    hyp_terms = extract_clinical_terms(" ".join(hyp_parts))

    if not gold_terms and not hyp_terms:
        return {"precision": None, "recall": None, "f1": None, "gold_terms": [], "hyp_terms": []}

    tp = len(gold_terms & hyp_terms)
    precision = tp / len(hyp_terms) if hyp_terms else 0.0
    recall = tp / len(gold_terms) if gold_terms else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "gold_terms": sorted(gold_terms),
        "hyp_terms": sorted(hyp_terms),
        "matched": sorted(gold_terms & hyp_terms),
    }


def run_asr_benchmark(
    filename: str,
    hypothesis: str,
    session_work: Path,
    *,
    report_json: dict[str, Any] | None = None,
) -> dict[str, Any]:
    status = gold_status_for_upload(filename)
    clip_id = status.get("clip_id")
    reference = ""
    ref_source = "missing"

    if clip_id:
        reference, ref_source = load_reference_text(clip_id)

    result: dict[str, Any] = {
        "gold_status": status,
        "reference_source": ref_source,
        "wer": None,
        "entity_f1": None,
        "candidate_written": None,
    }

    if reference:
        result["wer"] = compute_wer(reference, hypothesis)
        if report_json:
            result["entity_f1"] = entity_f1(reference, report_json)
    elif clip_id and hypothesis.strip():
        candidate = write_gold_candidate(
            clip_id,
            hypothesis,
            note="Auto-generated from webapp Whisper — please correct and promote to references/",
        )
        result["candidate_written"] = str(candidate)
        result["gold_status"]["needs_user_review"] = True
        result["gold_status"]["message"] = (
            f"No human gold for {clip_id}. Edit candidate at {candidate}, "
            f"then copy to references/{clip_id}.txt"
        )

    out_path = session_work / "asr_benchmark.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["path"] = str(out_path)
    return result
