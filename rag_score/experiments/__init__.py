"""Experiment run tracking for rag-score.

This module provides:
- RunRecord: Complete snapshot of an evaluation run
- ExperimentStore: File-based storage with atomic writes
- build_run_record: Helper to construct a RunRecord from run components
- redact_secrets: Utility to redact secrets from config

Experimental: API may change without notice.
"""

from __future__ import annotations

from rag_score.experiments.helpers import build_run_record
from rag_score.experiments.models import (
    AggregateInfo,
    DatasetInfo,
    EnvironmentInfo,
    JudgeInfo,
    MetricInfo,
    PerformanceInfo,
    RunRecord,
)
from rag_score.experiments.redaction import redact_error_message, redact_secrets
from rag_score.experiments.storage import ExperimentStore, RunDirectoryExistsError

__all__ = [
    # Models
    "AggregateInfo",
    "DatasetInfo",
    "EnvironmentInfo",
    # Storage
    "ExperimentStore",
    "JudgeInfo",
    "MetricInfo",
    "PerformanceInfo",
    "RunDirectoryExistsError",
    "RunRecord",
    # Helpers
    "build_run_record",
    # Redaction
    "redact_error_message",
    "redact_secrets",
]