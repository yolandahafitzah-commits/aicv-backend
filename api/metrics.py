"""Prometheus HTTP and AI-specific metrics instrumentation for the AICV API."""

import logging
from typing import Any

from fastapi import FastAPI

logger = logging.getLogger(__name__)

try:
    from prometheus_client import Counter, Gauge, Histogram
    from prometheus_fastapi_instrumentator import Instrumentator

    _PROMETHEUS_AVAILABLE = True
except ImportError:
    _PROMETHEUS_AVAILABLE = False

_TRAINING_STATE_MAP = {
    "idle": 0,
    "running": 1,
    "completed": 2,
    "failed": -1,
}

if _PROMETHEUS_AVAILABLE:
    RANKING_REQUESTS_TOTAL = Counter(
        "aicv_ranking_requests_total",
        "Total CV ranking requests processed by endpoint, method, and model.",
        ["endpoint", "method", "model"],
    )
    RANKING_CANDIDATES_TOTAL = Counter(
        "aicv_ranking_candidates_processed_total",
        "Total candidate CVs evaluated across ranking requests.",
        ["method"],
    )
    RANKING_DURATION_SECONDS = Histogram(
        "aicv_ranking_duration_seconds",
        "Duration of CV ranking computation in seconds.",
        ["endpoint", "method"],
        buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    )
    TRAINING_STATE_GAUGE = Gauge(
        "aicv_training_state",
        "Current fine-tuning state (0=idle, 1=running, 2=completed, -1=failed).",
    )
    FEEDBACK_RECORDS_GAUGE = Gauge(
        "aicv_feedback_records_total",
        "Total HRD feedback training records stored on disk.",
    )


def setup_metrics(app: FastAPI) -> None:
    """Attach Prometheus HTTP instrumentation and expose GET /metrics."""
    if not _PROMETHEUS_AVAILABLE:
        logger.warning(
            "prometheus-fastapi-instrumentator belum terpasang; endpoint /metrics dinonaktifkan."
        )
        return

    Instrumentator(
        should_group_status_codes=False,
        should_ignore_untemplated=True,
        excluded_handlers=["/metrics"],
    ).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


def record_ranking_metrics(
    *,
    endpoint: str,
    method: str,
    model: str,
    candidate_count: int,
    duration_seconds: float,
) -> None:
    """Record counters and latency histogram for a completed ranking request."""
    if not _PROMETHEUS_AVAILABLE:
        return
    RANKING_REQUESTS_TOTAL.labels(
        endpoint=endpoint,
        method=method,
        model=model,
    ).inc()
    if candidate_count > 0:
        RANKING_CANDIDATES_TOTAL.labels(method=method).inc(candidate_count)
    RANKING_DURATION_SECONDS.labels(endpoint=endpoint, method=method).observe(
        max(0.0, duration_seconds)
    )


def set_training_state(state: str) -> None:
    """Update Prometheus gauge reflecting current background training state."""
    if not _PROMETHEUS_AVAILABLE:
        return
    TRAINING_STATE_GAUGE.set(_TRAINING_STATE_MAP.get(state, 0))


def set_feedback_count(count: int) -> None:
    """Update Prometheus gauge reflecting total saved HRD feedback records."""
    if not _PROMETHEUS_AVAILABLE:
        return
    FEEDBACK_RECORDS_GAUGE.set(max(0, count))


def init_ai_gauges(feedback_count: int, state: str = "idle") -> None:
    """Initialize AI gauges on FastAPI startup."""
    set_feedback_count(feedback_count)
    set_training_state(state)
