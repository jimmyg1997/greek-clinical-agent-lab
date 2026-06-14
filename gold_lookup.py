"""Link uploaded audio to suicide-prevention gold corpus (WER / entity benchmarks)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

def gold_data_root() -> Path:
    configured = os.environ.get("GOLD_DATASET_ROOT", "").strip()
    if configured:
        return Path(configured)
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        candidate = (
            ancestor
            / "suicide-prevention-meeting-transcipts-analysis"
            / "quality_analysis"
            / "data"
        )
        if (candidate / "manifest.json").exists():
            return candidate
    return here.parents[4] / "suicide-prevention-meeting-transcipts-analysis" / "quality_analysis" / "data"


def _load_manifest() -> list[dict[str, Any]]:
    path = gold_data_root() / "manifest.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _load_registry() -> dict[str, Any]:
    path = gold_data_root() / "gold_registry.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def find_clip_by_filename(filename: str) -> dict[str, Any] | None:
    name = Path(filename).name
    for entry in _load_manifest():
        if entry.get("filename") == name:
            return entry
    return None


def load_reference_text(clip_id: str) -> tuple[str, str]:
    """Return (text, source) where source is human | draft | missing."""
    root = gold_data_root()
    registry = _load_registry()
    ref_path = root / "references" / f"{clip_id}.txt"
    if ref_path.exists():
        text = ref_path.read_text(encoding="utf-8").strip()
        if text and len(text) >= 20:
            row = registry.get(clip_id, {})
            if row.get("human_reviewed"):
                return text, "human"
            return text, "draft"

    sheet_path = root / "sheet_transcripts" / f"{clip_id}.txt"
    if sheet_path.exists():
        text = sheet_path.read_text(encoding="utf-8").strip()
        if text and len(text) >= 20 and text.lower() != "test transcript":
            return text, "sheet"

    return "", "missing"


def gold_status_for_upload(filename: str) -> dict[str, Any]:
    clip = find_clip_by_filename(filename)
    if not clip:
        return {
            "clip_id": None,
            "filename": filename,
            "has_gold": False,
            "human_reviewed": False,
            "reference_source": "missing",
            "reference_chars": 0,
            "needs_user_review": True,
            "message": "No matching clip in gold manifest — benchmark will create a candidate file.",
        }

    clip_id = str(clip["clip_id"])
    registry = _load_registry()
    row = registry.get(clip_id, {})
    human = bool(row.get("human_reviewed"))
    ref_text, ref_source = load_reference_text(clip_id)

    return {
        "clip_id": clip_id,
        "filename": filename,
        "has_gold": bool(ref_text),
        "human_reviewed": human,
        "reference_source": ref_source,
        "reference_chars": len(ref_text),
        "needs_user_review": not human and not ref_text,
        "message": (
            "Using human-reviewed gold — no action needed."
            if human
            else (
                "Using draft/sheet reference — review recommended."
                if ref_text
                else "No gold yet — please review generated candidate once."
            )
        ),
        "reference_path": str(gold_data_root() / "references" / f"{clip_id}.txt"),
        "candidate_path": str(
            gold_data_root().parent / "webapp_gold_candidates" / f"{clip_id}.txt"
        ),
    }


def write_gold_candidate(clip_id: str, transcript: str, *, note: str = "") -> Path:
    """Save ASR output as editable candidate when no human gold exists."""
    out_dir = gold_data_root().parent / "webapp_gold_candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{clip_id}.txt"
    header = (
        f"# Gold candidate for {clip_id}\n"
        f"# Edit this file, then copy to data/references/{clip_id}.txt\n"
        f"# and run: python -m quality_analysis.run mark-reviewed --clip-ids {clip_id}\n"
    )
    if note:
        header += f"# {note}\n"
    header += "\n"
    path.write_text(header + transcript.strip() + "\n", encoding="utf-8")
    return path
