"""Experiment run tracking for rag-score.

This module provides:
- RunRecord: Complete snapshot of an evaluation run
- ExperimentStore: File-based storage with atomic writes
- build_run_record: Helper to construct a RunRecord from run components
- redact_secrets: Utility to redact secrets from config
- compare_runs: Compare two experiment runs with statistical analysis

Experimental: API may change without notice.
"""

from __future__ import annotations

from rag_score.experiments.comparison import (
    ComparisonResult,
    MetricComparison,
    PerformanceComparison,
    compare_runs,
    format_comparison_table,
)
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
from rag_score.experiments.storage import ExperimentStore, RunDirectoryExistsError, validate_run_id

__all__ = [
    "AggregateInfo",
    "ComparisonResult",
    "DatasetInfo",
    "EnvironmentInfo",
    "ExperimentStore",
    "JudgeInfo",
    "MetricComparison",
    "MetricInfo",
    "PerformanceComparison",
    "PerformanceInfo",
    "RunDirectoryExistsError",
    "RunRecord",
    "build_run_record",
    "compare_runs",
    "format_comparison_table",
    "redact_error_message",
    "redact_secrets",
    "validate_run_id",
]