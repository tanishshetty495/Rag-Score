"""Helper functions for building RunRecord objects from run data."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from rag_score.core.runner import RunConfig, RunReport
from rag_score.core.types import TestCase
from rag_score.datasets.models import BenchmarkDataset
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


def _get_git_commit() -> str | None:
    """Get the current git commit hash, or None if not available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except OSError:
        # git not available or other OS error
        pass
    return None


def _get_environment_info() -> EnvironmentInfo:
    """Collect environment information."""
    return EnvironmentInfo(
        rag_score_version="0.13.0",  # TODO: get from package metadata
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        platform=platform.platform(),
        git_commit=_get_git_commit(),
    )


import platform
import sys


def _compute_latency_percentiles(
    latencies: list[float],
) -> tuple[float | None, float | None, float | None]:
    """Compute mean, p50, p95 from a list of latencies.

    Uses nearest-rank method for percentiles (consistent with numpy.percentile
    with interpolation='nearest').

    Returns:
        Tuple of (mean, p50, p95) or (None, None, None) if empty.
    """
    if not latencies:
        return None, None, None

    sorted_latencies = sorted(latencies)
    n = len(sorted_latencies)

    mean = sum(sorted_latencies) / n

    # Nearest-rank percentile
    def percentile(p: float) -> float:
        idx = int((p / 100) * n)
        if idx >= n:
            idx = n - 1
        return sorted_latencies[idx]

    p50 = percentile(50)
    p95 = percentile(95)

    return mean, p50, p95


def _compute_aggregates(
    report: RunReport,
    test_cases: list[TestCase],
) -> dict[str, AggregateInfo]:
    """Compute per-metric aggregates from a RunReport.

    Errored cases are excluded from the mean and counted in error_count.
    """
    # Group scores by metric name
    scores_by_metric: dict[str, list[float]] = {}
    for score in report.scores:
        scores_by_metric.setdefault(score.metric_name, []).append(score.score_value)

    # Count errors per test case (not per metric)
    errored_case_ids = {r.test_case_id for r in report.results if r.error is not None}
    error_count = len(errored_case_ids)

    aggregates = {}
    for metric_name, scores in scores_by_metric.items():
        aggregates[metric_name] = AggregateInfo(
            mean=sum(scores) / len(scores) if scores else None,
            scored_count=len(scores),
            error_count=error_count,
        )

    return aggregates


def _compute_performance(
    report: RunReport,
    telemetry_enabled: bool,
) -> PerformanceInfo:
    """Compute performance summary from a RunReport.

    Latency is measured as retrieval_latency_ms + generation_latency_ms
    from each EvalResult. Only successful (non-error) results are included.

    Percentiles use nearest-rank method.
    """
    latencies: list[float] = []
    total_tokens = 0
    total_cost = 0.0
    has_tokens = False
    has_cost = False

    for result in report.results:
        if result.error is not None:
            continue

        # Latency: retrieval + generation
        if result.retrieval_latency_ms is not None and result.generation_latency_ms is not None:
            latencies.append(result.retrieval_latency_ms + result.generation_latency_ms)

        # Tokens
        if result.total_tokens is not None:
            total_tokens += result.total_tokens
            has_tokens = True

        # Cost
        if result.estimated_cost_usd is not None:
            total_cost += result.estimated_cost_usd
            has_cost = True

    latency_mean, latency_p50, latency_p95 = _compute_latency_percentiles(latencies)

    return PerformanceInfo(
        latency_mean_ms=latency_mean,
        latency_p50_ms=latency_p50,
        latency_p95_ms=latency_p95,
        total_tokens=total_tokens if has_tokens else None,
        total_tokens_estimated=has_tokens,  # True if telemetry was enabled
        total_cost_usd=total_cost if has_cost else None,
        total_cost_estimated=has_cost,
        total_retries=0,  # Could be populated from judge cache stats if available
    )


def _build_dataset_info(
    dataset: BenchmarkDataset | list[TestCase] | str | Path,
    dataset_path: str | Path | None,
) -> DatasetInfo:
    """Build DatasetInfo from various dataset representations."""
    if isinstance(dataset, BenchmarkDataset):
        return DatasetInfo(
            name=dataset.name,
            version=dataset.version,
            case_count=len(dataset.cases),
            content_hash=dataset.compute_hash(),
            path=str(dataset_path) if dataset_path else dataset.name,
            inferred=False,
        )

    if isinstance(dataset, list):
        # Legacy TestCase list - infer name from path
        path = Path(dataset_path) if dataset_path else Path("unknown")
        name = path.stem or "legacy"
        return DatasetInfo(
            name=name,
            version="0.0.0",
            case_count=len(dataset),
            content_hash=_compute_legacy_hash(dataset),
            path=str(path.name),  # Filename only
            inferred=True,
        )

    # String path
    path = Path(dataset)
    return DatasetInfo(
        name=path.stem or "unknown",
        version="0.0.0",
        case_count=0,  # Unknown without loading
        content_hash="",
        path=path.name,
        inferred=True,
    )


def _compute_legacy_hash(test_cases: list[TestCase]) -> str:
    """Compute a content hash for legacy test cases using the same
    canonical path as the benchmark format."""
    import hashlib

    # Sort by test_case_id for order independence
    sorted_cases = sorted(test_cases, key=lambda tc: tc.test_case_id)

    case_dicts = []
    for tc in sorted_cases:
        # Build a canonical representation matching BenchmarkCase fields
        case_dict = {
            "id": tc.test_case_id,
            "question": tc.question,
            "reference": tc.ground_truth_answer,
            "expected_doc_ids": tc.expected_doc_ids,
            "relevant_context": [],  # Legacy format doesn't have this
            "difficulty_category": tc.difficulty_category,
            "metadata": tc.metadata,
        }
        # Remove None values for consistency
        case_dict = {k: v for k, v in case_dict.items() if v is not None}
        # Sort metadata keys
        metadata = case_dict.get("metadata")
        if isinstance(metadata, dict):
            case_dict["metadata"] = dict(sorted(metadata.items()))
        case_dicts.append(case_dict)

    json_str = json.dumps(case_dicts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(json_str.encode("utf-8")).hexdigest()


def _build_metrics_info(
    metrics: list[Any],  # Metric instances from registry
) -> list[MetricInfo]:
    """Build MetricInfo list from metric instances."""
    infos = []
    for m in metrics:
        params = {}
        # Try to extract parameters from the metric
        if hasattr(m, "k"):  # e.g., PrecisionAtK
            params["k"] = m.k
        if hasattr(m, "model_name"):  # e.g., local ML metrics
            params["model_name"] = m.model_name
        infos.append(MetricInfo(name=m.name, parameters=params))
    return infos


def _build_judge_info(judge: Any | None) -> JudgeInfo | None:
    """Build JudgeInfo from a judge instance."""
    if judge is None:
        return None

    # Judge classes have provider and model attributes
    provider = getattr(judge, "provider", "unknown")
    model = getattr(judge, "model", getattr(judge, "model_name", "unknown"))

    return JudgeInfo(provider=provider, model=model)


def build_run_record(
    report: RunReport,
    run_config: RunConfig,
    test_cases: list[TestCase],
    dataset: BenchmarkDataset | list[TestCase] | str | Path,
    dataset_path: str | Path | None,
    metrics: list[Any],
    judge: Any | None,
    raw_config: dict[str, Any],
    start_time: datetime,
    end_time: datetime,
    status: str = "completed",
    error_message: str | None = None,
    notes: str | None = None,
    tags: list[str] | None = None,
) -> RunRecord:
    """Build a RunRecord from run components.

    Args:
        report: The RunReport from run_evaluation
        run_config: The RunConfig used for the run
        test_cases: The test cases that were evaluated
        dataset: The dataset (BenchmarkDataset, TestCase list, or path)
        dataset_path: Path to the dataset file
        metrics: List of metric instances used
        judge: The judge instance used (or None)
        raw_config: The raw config dict BEFORE env/secret resolution
        start_time: Run start time
        end_time: Run end time
        status: "completed" or "failed"
        error_message: Error message if status is "failed"
        notes: Optional user notes
        tags: Optional user tags

    Returns:
        A RunRecord ready for storage.
    """
    # Redact the raw config snapshot (before env resolution)
    redacted_config = redact_secrets(raw_config)

    # Build dataset info
    dataset_info = _build_dataset_info(dataset, dataset_path)

    # Build aggregates
    aggregates = _compute_aggregates(report, test_cases)

    # Build performance
    telemetry_enabled = run_config.telemetry is not None
    performance = _compute_performance(report, telemetry_enabled)

    # Build environment
    environment = _get_environment_info()

    # Duration
    duration = (end_time - start_time).total_seconds()

    # If failed, add redacted error to config snapshot for visibility
    if status == "failed" and error_message:
        redacted_config["_run_error"] = redact_error_message(error_message)

    return RunRecord(
        schema_version=1,
        run_id=run_config.run_id,
        project_name=run_config.project_name,
        created_at=start_time,
        status=status,  # type: ignore[arg-type]
        duration_seconds=duration,
        environment=environment,
        dataset=dataset_info,
        config_snapshot=redacted_config,
        metrics=_build_metrics_info(metrics),
        judge_info=_build_judge_info(judge),
        seed=run_config.seed if hasattr(run_config, "seed") else None,
        aggregates=aggregates,
        performance=performance,
        notes=notes,
        tags=tags or [],
    )