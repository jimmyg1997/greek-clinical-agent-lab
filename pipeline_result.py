"""Shared result type for all framework pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineResult:
    framework: str
    success: bool = False
    transcript: str = ""
    report_json: dict[str, Any] = field(default_factory=dict)
    markdown: str = ""
    trace: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    fix_attempts: int = 0
    elapsed_sec: float = 0.0
