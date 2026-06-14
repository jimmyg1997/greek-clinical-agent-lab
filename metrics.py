"""Prometheus metrics for Grafana dashboards."""

from __future__ import annotations

import time
from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

PIPELINE_RUNS = Counter(
    "clinical_pipeline_runs_total",
    "Pipeline executions",
    ["framework", "status"],
)
PIPELINE_DURATION = Histogram(
    "clinical_pipeline_duration_seconds",
    "Pipeline wall time",
    ["framework"],
    buckets=(1, 5, 10, 20, 30, 60, 120, 300),
)
PIPELINE_STEP = Counter(
    "clinical_pipeline_steps_total",
    "Individual pipeline steps",
    ["framework", "step"],
)
ACTIVE_PIPELINES = Gauge(
    "clinical_pipeline_active",
    "Currently running pipelines",
    ["framework"],
)
WHISPER_CHARS = Histogram(
    "clinical_whisper_transcript_chars",
    "Transcript length from Whisper",
    buckets=(50, 100, 200, 500, 1000, 2000, 5000),
)

_active: dict[str, float] = {}


def record_framework_start(framework: str) -> None:
    ACTIVE_PIPELINES.labels(framework=framework).inc()
    _active[framework] = time.perf_counter()


def record_framework_done(framework: str, success: bool, elapsed_sec: float) -> None:
    ACTIVE_PIPELINES.labels(framework=framework).dec()
    status = "success" if success else "failure"
    PIPELINE_RUNS.labels(framework=framework, status=status).inc()
    PIPELINE_DURATION.labels(framework=framework).observe(elapsed_sec)
    _active.pop(framework, None)


def record_step(framework: str, step: str) -> None:
    PIPELINE_STEP.labels(framework=framework, step=step).inc()


def record_transcript_chars(n: int) -> None:
    if n > 0:
        WHISPER_CHARS.observe(n)


def metrics_response() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
