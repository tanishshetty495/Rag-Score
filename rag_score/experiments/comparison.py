"""Run comparison logic for experiment tracking.

Provides:
- compare_runs(): Python API for comparing two runs
- Typed models for comparison results
- Compatibility checks between runs
- Constraint evaluation for CI gates
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from rag_score.experiments.models import RunRecord
from rag_score.experiments.statistics import (
    compare_paired,
    holm_bonferroni,
    welch_t_test_unpaired,
)
from rag_score.experiments.storage import ExperimentStore, validate_run_id

# Per-case scores filename inside run directory
PER_CASE_SCORES_FILENAME = "per_case_scores.json"


@dataclass
class MetricComparison:
    """Comparison result for a single metric."""

    metric_name: str
    # Basic stats
    mean_a: float | None
    mean_b: float | None
    delta: float | None
    rel_delta: float | None
    scored_a: int
    scored_b: int
    errors_a: int
    errors_b: int
    # Paired analysis (when available)
    paired: bool = False
    n_paired: int = 0
    ci_lower: float | None = None
    ci_upper: float | None = None
    cohens_d: float | None = None
    p_value: float | None = None
    p_adjusted: float | None = None
    p_method: str | None = None
    n_improved: int = 0
    n_unchanged: int = 0
    n_worsened: int = 0
    # Unpaired analysis (fallback)
    unpaired: bool = False
    n_a: int = 0
    n_b: int = 0
    note: str | None = None
    # Constraint evaluation
    constraint_violated: bool = False
    constraint_type: str | None = None  # "max_regression" or "min_improvement"
    constraint_threshold: float | None = None
    constraint_details: str | None = None


@dataclass
class PerformanceComparison:
    """Comparison result for performance metrics."""

    metric_name: str
    value_a: float | None
    value_b: float | None
    delta: float | None
    rel_delta: float | None


@dataclass
class ComparisonResult:
    """Complete comparison result between two runs."""

    run_a_id: str
    run_b_id: str
    run_a_record: RunRecord
    run_b_record: RunRecord
    timestamp: datetime = field(default_factory=datetime.now)
    # Compatibility
    compatible: bool = True
    compatibility_warnings: list[str] = field(default_factory=list)
    compatibility_errors: list[str] = field(default_factory=list)
    # Metric comparisons
    metrics: list[MetricComparison] = field(default_factory=list)
    # Performance comparisons
    performance: list[PerformanceComparison] = field(default_factory=list)
    # Constraints
    constraints_passed: bool = True
    constraint_violations: list[str] = field(default_factory=list)
    constraint_errors: list[str] = field(default_factory=list)
    # Summary
    schema_version: int = 1

    def to_json_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict with deterministic key order."""
        # Helper to convert dataclass to dict with ordered keys
        def dc_to_dict(obj: Any) -> dict[str, Any] | Any:
            if hasattr(obj, "__dataclass_fields__"):
                result: dict[str, Any] = {}
                for f in obj.__dataclass_fields__:
                    val = getattr(obj, f)
                    if val is not None:
                        # Handle nested dataclasses
                        if hasattr(val, "__dataclass_fields__"):
                            val = dc_to_dict(val)
                        elif isinstance(val, list):
                            val = [dc_to_dict(v) if hasattr(v, "__dataclass_fields__") else v for v in val]
                        result[f] = val
                return result
            return obj

        # Build ordered dict
        result: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_a": self.run_a_id,
            "run_b": self.run_b_id,
            "compatible": self.compatible,
            "compatibility_warnings": self.compatibility_warnings,
            "compatibility_errors": self.compatibility_errors,
            "metrics": [],
            "performance": [],
            "constraints_passed": self.constraints_passed,
            "constraint_violations": self.constraint_violations,
        }

        # Metrics with deterministic order
        for m in self.metrics:
            metric_dict = {
                "metric_name": m.metric_name,
                "mean_a": m.mean_a,
                "mean_b": m.mean_b,
                "delta": m.delta,
                "rel_delta": m.rel_delta,
                "scored_a": m.scored_a,
                "scored_b": m.scored_b,
                "errors_a": m.errors_a,
                "errors_b": m.errors_b,
                "paired": m.paired,
            }
            if m.paired:
                metric_dict.update({
                    "n_paired": m.n_paired,
                    "ci_lower": m.ci_lower,
                    "ci_upper": m.ci_upper,
                    "cohens_d": m.cohens_d,
                    "p_value": m.p_value,
                    "p_adjusted": m.p_adjusted,
                    "p_method": m.p_method,
                    "n_improved": m.n_improved,
                    "n_unchanged": m.n_unchanged,
                    "n_worsened": m.n_worsened,
                })
            if m.unpaired:
                metric_dict.update({
                    "unpaired": True,
                    "n_a": m.n_a,
                    "n_b": m.n_b,
                    "note": m.note,
                })
            if m.constraint_violated:
                metric_dict.update({
                    "constraint_violated": True,
                    "constraint_type": m.constraint_type,
                    "constraint_threshold": m.constraint_threshold,
                    "constraint_details": m.constraint_details,
                })
            result["metrics"].append(metric_dict)

        # Performance with deterministic order
        for p in self.performance:
            perf_dict = {
                "metric_name": p.metric_name,
                "value_a": p.value_a,
                "value_b": p.value_b,
                "delta": p.delta,
                "rel_delta": p.rel_delta,
            }
            result["performance"].append(perf_dict)

        # Sanitize NaN/inf before returning
        sanitized = _sanitize_for_json(result)
        return cast(dict[str, Any], sanitized)

    def to_json_string(self) -> str:
        """Serialize to JSON string with allow_nan=False to catch any leaks."""
        import json
        return json.dumps(self.to_json_dict(), allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NaN and +/-inf to None for valid JSON serialization."""
    import math
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_for_json(v) for v in obj)
    return obj


def _fmt_float(val: float | None) -> str:
    """Format float for table output, showing 'n/a' for None/NaN/inf."""
    import math
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "n/a"
    return f"{val:.3f}"


class InvalidPerCaseScoresError(ValueError):
    """Raised when per_case_scores.json exists but has invalid structure or content."""


def _load_per_case_scores(
    store: ExperimentStore, run_id: str
) -> dict[str, dict[str, float]] | None:
    """Load per-case scores from a run directory.

    Returns:
        Dict mapping case_id -> {metric_name: score}, or None if file missing (legacy fallback)

    Raises:
        ValueError: If per_case_scores.json exists but is malformed or has invalid structure
    """
    run_dir = store._run_dir(run_id)
    scores_file = run_dir / PER_CASE_SCORES_FILENAME
    if not scores_file.exists():
        return None  # Legacy fallback - missing file is OK

    try:
        with open(scores_file, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Malformed per_case_scores.json for run '{run_id}': {e}") from None
    except OSError as e:
        raise ValueError(f"Failed to read per_case_scores.json for run '{run_id}': {e}") from None

    if not isinstance(data, dict):
        raise InvalidPerCaseScoresError(f"Invalid per_case_scores.json format in run '{run_id}': expected dict, got {type(data).__name__}")

    # Empty file {} -> treat as missing (no per-case scores available)
    if not data:
        return None

    # Validate structure: {case_id: {metric: score}}
    result = {}
    non_finite_count = 0
    for case_id, metrics in data.items():
        if not isinstance(metrics, dict):
            raise InvalidPerCaseScoresError(f"Invalid per_case_scores.json in run '{run_id}': case '{case_id}' has non-dict value")
        case_result = {}
        for metric_name, score in metrics.items():
            if score is None:
                continue
            try:
                score_float = float(score)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid score for case '{case_id}', metric '{metric_name}': expected number, got {type(score).__name__}")
            if math.isnan(score_float) or math.isinf(score_float):
                non_finite_count += 1
                continue  # Exclude non-finite scores
            case_result[metric_name] = score_float
        if case_result:
            result[case_id] = case_result

    if non_finite_count > 0:
        warnings.warn(
            f"Run '{run_id}': excluded {non_finite_count} non-finite score(s) from per-case analysis",
            UserWarning,
        )

    # Return empty dict if file exists but has no valid data (distinguishes from missing file)
    return result


def _match_cases(
    scores_a: dict[str, dict[str, float]],
    scores_b: dict[str, dict[str, float]],
) -> tuple[dict[str, tuple[dict[str, float], dict[str, float]]], dict[str, int]]:
    """Match cases between two runs by case_id.

    Returns:
        Tuple of (matched_cases, match_stats)
        matched_cases: {case_id: (metrics_a, metrics_b)} for cases present in both
        match_stats: Dict with counts (matched, only_in_a, only_in_b, duplicates_a, duplicates_b)
    """

    # Check for duplicate case IDs
    counts_a: dict[str, int] = {}
    counts_b: dict[str, int] = {}
    for cid in scores_a:
        counts_a[cid] = counts_a.get(cid, 0) + 1
    for cid in scores_b:
        counts_b[cid] = counts_b.get(cid, 0) + 1

    duplicates_a = sum(1 for c in counts_a.values() if c > 1)
    duplicates_b = sum(1 for c in counts_b.values() if c > 1)

    # Find common case IDs
    set_a = set(scores_a.keys())
    set_b = set(scores_b.keys())
    common = set_a & set_b
    only_a = set_a - set_b
    only_b = set_b - set_a

    # Build matched pairs (using first occurrence if duplicates)
    matched = {}
    for cid in common:
        # Get first valid metrics for this case_id
        metrics_a = scores_a[cid]
        metrics_b = scores_b[cid]
        matched[cid] = (metrics_a, metrics_b)

    stats = {
        "matched": len(matched),
        "only_in_a": len(only_a),
        "only_in_b": len(only_b),
        "duplicates_a": duplicates_a,
        "duplicates_b": duplicates_b,
    }

    return matched, stats


def _extract_paired_scores(
    matched: dict[str, tuple[dict[str, float], dict[str, float]]],
    metric_name: str,
) -> tuple[list[float], list[float], int]:
    """Extract paired scores for a metric from matched cases.

    Returns:
        Tuple of (scores_a, scores_b, n_errors)
        where scores are lists of floats for cases where both have the metric
    """
    scores_a = []
    scores_b = []
    errors = 0

    for metrics_a, metrics_b in matched.values():
        has_a = metric_name in metrics_a
        has_b = metric_name in metrics_b

        if has_a and has_b:
            scores_a.append(metrics_a[metric_name])
            scores_b.append(metrics_b[metric_name])
        elif has_a or has_b:
            # Metric missing in one run for this case
            errors += 1

    return scores_a, scores_b, errors


def check_compatibility(
    run_a: RunRecord,
    run_b: RunRecord,
    allow_different_datasets: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Check compatibility between two runs.

    Returns:
        Tuple of (compatible, warnings, errors)
    """
    warnings_list = []
    errors_list = []

    # Dataset content hash
    if run_a.dataset.content_hash != run_b.dataset.content_hash:
        msg = (
            f"Dataset content hash differs: "
            f"A={run_a.dataset.content_hash[:16]}..., "
            f"B={run_b.dataset.content_hash[:16]}..."
        )
        if allow_different_datasets:
            warnings_list.append(msg + " (proceeding with --allow-different-datasets)")
        else:
            errors_list.append(msg + " (use --allow-different-datasets to proceed)")

    # Case count
    if run_a.dataset.case_count != run_b.dataset.case_count:
        warnings_list.append(
            f"Case count differs: A={run_a.dataset.case_count}, "
            f"B={run_b.dataset.case_count}"
        )

    # Metric names and parameters
    metrics_a = {m.name: m.parameters for m in run_a.metrics}
    metrics_b = {m.name: m.parameters for m in run_b.metrics}

    names_a = set(metrics_a.keys())
    names_b = set(metrics_b.keys())

    only_in_a = names_a - names_b
    only_in_b = names_b - names_a
    common = names_a & names_b

    if only_in_a:
        warnings_list.append(f"Metrics only in run A: {', '.join(sorted(only_in_a))}")
    if only_in_b:
        warnings_list.append(f"Metrics only in run B: {', '.join(sorted(only_in_b))}")

    # Check parameter mismatches for common metrics
    for name in common:
        if metrics_a[name] != metrics_b[name]:
            warnings_list.append(
                f"Metric '{name}' has different parameters: "
                f"A={metrics_a[name]}, B={metrics_b[name]}"
            )

    # rag-score version
    if run_a.environment.rag_score_version != run_b.environment.rag_score_version:
        warnings_list.append(
            f"rag-score version differs: "
            f"A={run_a.environment.rag_score_version}, "
            f"B={run_b.environment.rag_score_version}"
        )

    # Judge model
    judge_a = run_a.judge_info
    judge_b = run_b.judge_info
    if (
        judge_a
        and judge_b
        and (judge_a.provider != judge_b.provider or judge_a.model != judge_b.model)
    ):
        warnings_list.append(
            f"Judge differs: A={judge_a.provider}/{judge_a.model}, "
            f"B={judge_b.provider}/{judge_b.model}"
        )

    compatible = len(errors_list) == 0
    return compatible, warnings_list, errors_list


def evaluate_constraints(
    result: ComparisonResult,
    max_regression: dict[str, float],
    min_improvement: dict[str, float],
    require_significance: bool,
    alpha: float,
) -> tuple[bool, list[str], list[str]]:
    """Evaluate constraint violations and errors.

    Returns:
        Tuple of (all_passed, violations_list, errors_list)
        violations_list: legitimate constraint failures (exit 1)
        errors_list: invalid constraints (missing metric, n=0) -> exit 2
    """
    violations = []
    errors = []

    for metric_comp in result.metrics:
        name = metric_comp.metric_name
        delta = metric_comp.delta

        if delta is None:
            # Missing metric or no scores
            if name in max_regression or name in min_improvement:
                errors.append(
                    f"{name}: constrained but delta is unavailable (missing metric or no scored cases)"
                )
                metric_comp.constraint_violated = True
                metric_comp.constraint_type = "missing"
            continue

        # Check for n=0 (no scored cases but delta exists somehow)
        # This is a safeguard - if scored_count is 0 in both runs
        if metric_comp.scored_a == 0 and metric_comp.scored_b == 0:
            if name in max_regression or name in min_improvement:
                errors.append(
                    f"{name}: constrained but no scored cases in either run (n=0)"
                )
                metric_comp.constraint_violated = True
                metric_comp.constraint_type = "n_zero"
            continue

        # Max regression: delta (B - A) must be >= threshold (threshold is negative or zero)
        if name in max_regression:
            threshold = max_regression[name]
            # delta >= threshold means improvement or acceptable regression
            # e.g., threshold=-0.02 means delta >= -0.02 (B can be at most 0.02 worse)
            # Use small tolerance for float precision at inclusive boundary
            _EPS = 1e-12
            if delta < threshold - _EPS:
                # Check significance if required
                if require_significance:
                    p_adj = metric_comp.p_adjusted
                    if p_adj is not None and p_adj < alpha:
                        violations.append(
                            f"{name}: regression {delta:.4f} exceeds threshold {threshold:.4f} "
                            f"(p_adj={p_adj:.4f} < {alpha})"
                        )
                        metric_comp.constraint_violated = True
                        metric_comp.constraint_type = "max_regression"
                        metric_comp.constraint_threshold = threshold
                        metric_comp.constraint_details = f"delta={delta:.4f}, p_adj={p_adj:.4f}"
                    elif p_adj is None:
                        violations.append(
                            f"{name}: regression {delta:.4f} exceeds threshold {threshold:.4f} "
                            f"but no significance test available (require_significance=True)"
                        )
                        metric_comp.constraint_violated = True
                        metric_comp.constraint_type = "max_regression"
                        metric_comp.constraint_threshold = threshold
                        metric_comp.constraint_details = f"delta={delta:.4f}, no p-value"
                else:
                    violations.append(
                        f"{name}: regression {delta:.4f} exceeds threshold {threshold:.4f}"
                    )
                    metric_comp.constraint_violated = True
                    metric_comp.constraint_type = "max_regression"
                    metric_comp.constraint_threshold = threshold
                    metric_comp.constraint_details = f"delta={delta:.4f}"

        # Min improvement: delta (B - A) must be >= threshold (threshold is positive)
        if name in min_improvement:
            threshold = min_improvement[name]
            # Use small tolerance for float precision at inclusive boundary
            _EPS = 1e-12
            if delta < threshold - _EPS:
                if require_significance:
                    p_adj = metric_comp.p_adjusted
                    if p_adj is not None and p_adj < alpha:
                        violations.append(
                            f"{name}: improvement {delta:.4f} below threshold {threshold:.4f} "
                            f"(p_adj={p_adj:.4f} < {alpha})"
                        )
                        metric_comp.constraint_violated = True
                        metric_comp.constraint_type = "min_improvement"
                        metric_comp.constraint_threshold = threshold
                        metric_comp.constraint_details = f"delta={delta:.4f}, p_adj={p_adj:.4f}"
                    elif p_adj is None:
                        violations.append(
                            f"{name}: improvement {delta:.4f} below threshold {threshold:.4f} "
                            f"but no significance test available (require_significance=True)"
                        )
                        metric_comp.constraint_violated = True
                        metric_comp.constraint_type = "min_improvement"
                        metric_comp.constraint_threshold = threshold
                        metric_comp.constraint_details = f"delta={delta:.4f}, no p-value"
                else:
                    violations.append(
                        f"{name}: improvement {delta:.4f} below threshold {threshold:.4f}"
                    )
                    metric_comp.constraint_violated = True
                    metric_comp.constraint_type = "min_improvement"
                    metric_comp.constraint_threshold = threshold
                    metric_comp.constraint_details = f"delta={delta:.4f}"

    all_passed = len(violations) == 0 and len(errors) == 0
    return all_passed, violations, errors


def compare_runs(
    run_a_id: str,
    run_b_id: str,
    store: ExperimentStore | None = None,
    store_dir: str | Path | None = None,
    metrics_filter: list[str] | None = None,
    allow_different_datasets: bool = False,
    confidence: float = 0.95,
    n_bootstrap: int = 10_000,
    n_permutation: int = 10_000,
    seed: int = 42,
    max_regression: dict[str, float] | None = None,
    min_improvement: dict[str, float] | None = None,
    require_significance: bool = False,
    alpha: float = 0.05,
) -> ComparisonResult:
    """Compare two experiment runs.

    Args:
        run_a_id: Baseline run ID
        run_b_id: Candidate run ID
        store: ExperimentStore instance (created from store_dir if not provided)
        store_dir: Experiment store directory (used if store not provided)
        metrics_filter: Optional list of metric names to compare (others excluded)
        allow_different_datasets: If True, proceed despite dataset hash mismatch
        confidence: Confidence level for bootstrap CI (default 0.95)
        n_bootstrap: Bootstrap resamples for CI (default 10,000)
        n_permutation: Permutation test resamples for n > 20 (default 10,000)
        seed: Random seed for reproducibility (default 42)
        max_regression: Dict metric -> max allowed negative delta (e.g., -0.02)
        min_improvement: Dict metric -> min required positive delta (e.g., 0.02)
        require_significance: Only count constraint violations if Holm-adjusted p < alpha
        alpha: Significance level for constraints (default 0.05)

    Returns:
        ComparisonResult with all comparisons and constraint evaluation

    Raises:
        ValueError: If run IDs invalid, runs not found, or no comparable metrics
    """
    # Validate run IDs (path traversal protection)
    validate_run_id(run_a_id)
    validate_run_id(run_b_id)

    if run_a_id == run_b_id:
        raise ValueError("Cannot compare a run with itself")

    # Initialize store
    if store is None:
        store = ExperimentStore(base_path=store_dir) if store_dir else ExperimentStore()

    # Load run records
    try:
        run_a = store.load(run_a_id)
    except FileNotFoundError:
        raise ValueError(f"Run not found: {run_a_id}")
    except (json.JSONDecodeError, ValueError) as e:
        raise ValueError(f"Failed to load run {run_a_id}: {e}")

    try:
        run_b = store.load(run_b_id)
    except FileNotFoundError:
        raise ValueError(f"Run not found: {run_b_id}")
    except (json.JSONDecodeError, ValueError) as e:
        raise ValueError(f"Failed to load run {run_b_id}: {e}")

    # Check compatibility
    compatible, compat_warnings, compat_errors = check_compatibility(
        run_a, run_b, allow_different_datasets
    )

    # Determine if we should force unpaired analysis due to different dataset hashes
    # When allow_different_datasets=True and hashes differ, matching case IDs don't prove valid pairing
    force_unpaired = (
        allow_different_datasets
        and run_a.dataset.content_hash != run_b.dataset.content_hash
    )

    result = ComparisonResult(
        run_a_id=run_a_id,
        run_b_id=run_b_id,
        run_a_record=run_a,
        run_b_record=run_b,
        compatible=compatible,
        compatibility_warnings=compat_warnings,
        compatibility_errors=compat_errors,
    )

    # Load per-case scores for paired analysis
    scores_a = _load_per_case_scores(store, run_a_id)
    scores_b = _load_per_case_scores(store, run_b_id)

    # Match cases if both have per-case scores
    matched_cases: dict[str, tuple[dict[str, float], dict[str, float]]] | None = None
    match_stats: dict[str, int] = {}
    if scores_a is not None and scores_b is not None:
        matched_cases, match_stats = _match_cases(scores_a, scores_b)
        if match_stats["only_in_a"] > 0:
            warnings.warn(
                f"{match_stats['only_in_a']} case(s) only in run A, excluded from paired analysis",
                UserWarning,
            )
        if match_stats["only_in_b"] > 0:
            warnings.warn(
                f"{match_stats['only_in_b']} case(s) only in run B, excluded from paired analysis",
                UserWarning,
            )
        if match_stats["duplicates_a"] > 0:
            warnings.warn(
                f"Run A has {match_stats['duplicates_a']} duplicate case ID(s)",
                UserWarning,
            )
        if match_stats["duplicates_b"] > 0:
            warnings.warn(
                f"Run B has {match_stats['duplicates_b']} duplicate case ID(s)",
                UserWarning,
            )

    # Determine metrics to compare
    metrics_a = {m.name: m for m in run_a.metrics}
    metrics_b = {m.name: m for m in run_b.metrics}
    all_metric_names = set(metrics_a.keys()) | set(metrics_b.keys())

    if metrics_filter:
        all_metric_names = all_metric_names & set(metrics_filter)

    if not all_metric_names:
        raise ValueError("No metrics to compare (after filtering)")

    # Collect p-values for Holm correction (paired metrics only)
    paired_p_values = []
    paired_metric_names = []

    # Compare each metric
    for metric_name in sorted(all_metric_names):
        agg_a = run_a.aggregates.get(metric_name)
        agg_b = run_b.aggregates.get(metric_name)

        scored_a = agg_a.scored_count if agg_a else 0
        scored_b = agg_b.scored_count if agg_b else 0
        errors_a = agg_a.error_count if agg_a else 0
        errors_b = agg_b.error_count if agg_b else 0
        mean_a = agg_a.mean if agg_a else None
        mean_b = agg_b.mean if agg_b else None

        if mean_a is not None and mean_b is not None:
            delta = mean_b - mean_a
            rel_delta = delta / mean_a if mean_a != 0 else None
        else:
            delta = None
            rel_delta = None

        metric_comp = MetricComparison(
            metric_name=metric_name,
            mean_a=mean_a,
            mean_b=mean_b,
            delta=delta,
            rel_delta=rel_delta,
            scored_a=scored_a,
            scored_b=scored_b,
            errors_a=errors_a,
            errors_b=errors_b,
        )

        # Try paired analysis if both runs have per-case scores and not forced unpaired
        if matched_cases is not None and not force_unpaired:
            if len(matched_cases) > 0:
                # There are matched cases - try paired analysis
                scores_a_list, scores_b_list, _pair_errors = _extract_paired_scores(
                    matched_cases, metric_name
                )
                if scores_a_list and scores_b_list and len(scores_a_list) == len(scores_b_list):
                    # Paired analysis available
                    n_paired = len(scores_a_list)
                    metric_comp.paired = True
                    metric_comp.n_paired = n_paired

                    # Paired comparison
                    paired_result = compare_paired(
                        scores_a_list,
                        scores_b_list,
                        confidence=confidence,
                        n_bootstrap=n_bootstrap,
                        n_permutation=n_permutation,
                        seed=seed,
                    )

                    metric_comp.ci_lower = paired_result["ci_lower"]
                    metric_comp.ci_upper = paired_result["ci_upper"]
                    metric_comp.cohens_d = paired_result["cohens_d"]
                    metric_comp.p_value = paired_result["p_value"]
                    metric_comp.p_method = paired_result["p_method"]
                    metric_comp.n_improved = paired_result["n_improved"]
                    metric_comp.n_unchanged = paired_result["n_unchanged"]
                    metric_comp.n_worsened = paired_result["n_worsened"]

                    # Collect for Holm correction
                    paired_p_values.append(paired_result["p_value"])
                    paired_metric_names.append(metric_name)

                    # Minimum sample size warning (heuristic: 20 paired cases)
                    if n_paired < 20:
                        warnings.warn(
                            f"Metric '{metric_name}': only {n_paired} paired cases "
                            f"(heuristic minimum: 20). Results may be unreliable.",
                            UserWarning,
                        )

                else:
                    # Not enough paired data for this metric, but both runs have per-case scores
                    # Try Welch's t-test on unpaired per-case scores
                    metric_comp.unpaired = True
                    metric_comp.n_a = scored_a
                    metric_comp.n_b = scored_b
                    if scores_a is not None and scores_b is not None:
                        # Extract unpaired scores for this metric from both runs
                        unpaired_scores_a = [
                            metrics[metric_name]
                            for metrics in scores_a.values()
                            if metric_name in metrics
                        ]
                        unpaired_scores_b = [
                            metrics[metric_name]
                            for metrics in scores_b.values()
                            if metric_name in metrics
                        ]
                        if len(unpaired_scores_a) >= 2 and len(unpaired_scores_b) >= 2:
                            try:
                                welch_result = welch_t_test_unpaired(unpaired_scores_a, unpaired_scores_b)
                                metric_comp.p_value = welch_result["p_value"]
                                metric_comp.p_method = welch_result["p_method"]
                                metric_comp.note = (
                                    f"Unpaired Welch's t-test (n_a={welch_result['n_a']}, n_b={welch_result['n_b']}; "
                                    f"assumes independent samples, unequal variance). "
                                    f"Pairing impossible: insufficient matched cases for this metric."
                                )
                            except (ImportError, ValueError) as e:
                                metric_comp.note = f"Insufficient paired data (n_paired={len(scores_a_list)}); Welch unavailable: {e}"
                        else:
                            metric_comp.note = f"Insufficient paired data (n_paired={len(scores_a_list)}); not enough unpaired scores for Welch"
                    else:
                        metric_comp.note = f"Insufficient paired data (n_paired={len(scores_a_list)})"
            else:
                # Both runs have per-case scores but NO case IDs match for this metric
                # Try Welch's t-test on unpaired per-case scores
                metric_comp.unpaired = True
                metric_comp.n_a = scored_a
                metric_comp.n_b = scored_b
                if scores_a is not None and scores_b is not None:
                    unpaired_scores_a = [
                        metrics[metric_name]
                        for metrics in scores_a.values()
                        if metric_name in metrics
                    ]
                    unpaired_scores_b = [
                        metrics[metric_name]
                        for metrics in scores_b.values()
                        if metric_name in metrics
                    ]
                    if len(unpaired_scores_a) >= 2 and len(unpaired_scores_b) >= 2:
                        try:
                            welch_result = welch_t_test_unpaired(unpaired_scores_a, unpaired_scores_b)
                            metric_comp.p_value = welch_result["p_value"]
                            metric_comp.p_method = welch_result["p_method"]
                            metric_comp.note = (
                                f"Unpaired Welch's t-test (n_a={welch_result['n_a']}, n_b={welch_result['n_b']}; "
                                f"assumes independent samples, unequal variance). "
                                f"Pairing impossible: no case IDs match between runs."
                            )
                        except (ImportError, ValueError) as e:
                            metric_comp.note = f"No matched cases; Welch unavailable: {e}"
                    else:
                        metric_comp.note = "No matched cases; not enough unpaired scores for Welch"
                else:
                    metric_comp.note = "No matched cases; per-case scores missing in one run"
        elif force_unpaired:
            # Dataset hashes differ with --allow-different-datasets: matching case IDs don't prove valid pairing
            # Force unpaired Welch analysis
            metric_comp.unpaired = True
            metric_comp.n_a = scored_a
            metric_comp.n_b = scored_b
            if scores_a is not None and scores_b is not None:
                unpaired_scores_a = [
                    metrics[metric_name]
                    for metrics in scores_a.values()
                    if metric_name in metrics
                ]
                unpaired_scores_b = [
                    metrics[metric_name]
                    for metrics in scores_b.values()
                    if metric_name in metrics
                ]
                if len(unpaired_scores_a) >= 2 and len(unpaired_scores_b) >= 2:
                    try:
                        welch_result = welch_t_test_unpaired(unpaired_scores_a, unpaired_scores_b)
                        metric_comp.p_value = welch_result["p_value"]
                        metric_comp.p_method = welch_result["p_method"]
                        metric_comp.note = (
                            f"Unpaired Welch's t-test (n_a={welch_result['n_a']}, n_b={welch_result['n_b']}; "
                            f"assumes independent samples, unequal variance). "
                            f"Pairing not assumed: dataset content hashes differ (--allow-different-datasets)."
                        )
                    except (ImportError, ValueError) as e:
                        metric_comp.note = f"Dataset hashes differ; Welch unavailable: {e}"
                else:
                    metric_comp.note = "Dataset hashes differ; not enough unpaired scores for Welch"
            else:
                metric_comp.note = "Dataset hashes differ; per-case scores missing in one run"
        else:
            # At least one run lacks per-case scores (file missing or empty after loading)
            metric_comp.unpaired = True
            metric_comp.n_a = scored_a
            metric_comp.n_b = scored_b
            metric_comp.note = "Per-case scores not available"

        result.metrics.append(metric_comp)

    # Apply Holm correction to paired metrics
    if paired_p_values:
        adjusted = holm_bonferroni(paired_p_values, alpha=alpha)
        for name, p_adj in zip(paired_metric_names, adjusted):
            for mc in result.metrics:
                if mc.metric_name == name:
                    mc.p_adjusted = p_adj
                    break

    # Performance comparisons
    perf_a = run_a.performance
    perf_b = run_b.performance

    perf_metrics = [
        ("latency_mean_ms", "Latency Mean (ms)"),
        ("latency_p50_ms", "Latency p50 (ms)"),
        ("latency_p95_ms", "Latency p95 (ms)"),
        ("total_tokens", "Total Tokens"),
        ("total_cost_usd", "Total Cost (USD)"),
    ]

    for attr, label in perf_metrics:
        val_a = getattr(perf_a, attr)
        val_b = getattr(perf_b, attr)
        if val_a is not None and val_b is not None:
            delta = val_b - val_a
            rel_delta = delta / val_a if val_a != 0 else None
        else:
            delta = None
            rel_delta = None

        result.performance.append(PerformanceComparison(
            metric_name=label,
            value_a=val_a,
            value_b=val_b,
            delta=delta,
            rel_delta=rel_delta,
        ))

    # Evaluate constraints
    if max_regression or min_improvement:
        passed, violations, errors = evaluate_constraints(
            result,
            max_regression or {},
            min_improvement or {},
            require_significance,
            alpha,
        )
        result.constraints_passed = passed
        result.constraint_violations = violations + errors  # Combine for backward compat
        # Store errors separately for CLI exit code logic
        result.constraint_errors = errors

    return result


def format_comparison_table(result: ComparisonResult, show_performance: bool = True) -> str:
    """Format comparison result as a markdown table."""
    lines = []

    # Header
    lines.append(f"# Run Comparison: {result.run_a_id} vs {result.run_b_id}")
    lines.append(f"Timestamp: {result.timestamp.isoformat()}")
    lines.append("")

    # Compatibility
    if not result.compatible:
        lines.append("## ⚠️ Compatibility Errors")
        for err in result.compatibility_errors:
            lines.append(f"- {err}")
        lines.append("")

    if result.compatibility_warnings:
        lines.append("## Compatibility Warnings")
        for warn in result.compatibility_warnings:
            lines.append(f"- {warn}")
        lines.append("")

    # Quality Metrics Table
    lines.append("## Quality Metrics")
    lines.append(
        "| Metric | Mean A | Mean B | Δ | Rel Δ | n_paired | CI (95%) | d | p_adj | Improved | Unchanged | Worsened | Note |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|"
    )

    for m in result.metrics:
        mean_a_str = _fmt_float(m.mean_a)
        mean_b_str = _fmt_float(m.mean_b)
        delta_str = _fmt_float(m.delta) if m.delta is not None else "n/a"
        rel_delta_str = f"{m.rel_delta:+.2%}" if m.rel_delta is not None else "n/a"

        if m.paired:
            n_str = str(m.n_paired)
            ci_str = (
                f"[{_fmt_float(m.ci_lower)}, {_fmt_float(m.ci_upper)}]"
                if m.ci_lower is not None and m.ci_upper is not None
                else "n/a"
            )
            d_str = _fmt_float(m.cohens_d)
            p_adj_str = f"{m.p_adjusted:.4f}" if m.p_adjusted is not None else "n/a"
            improved = str(m.n_improved)
            unchanged = str(m.n_unchanged)
            worsened = str(m.n_worsened)
            note = "paired"
        else:
            n_str = f"{m.n_a}/{m.n_b}"
            ci_str = "n/a"
            d_str = "n/a"
            p_adj_str = "n/a"
            improved = "n/a"
            unchanged = "n/a"
            worsened = "n/a"
            note = m.note or "unpaired"

        constraint_marker = " ⚠️" if m.constraint_violated else ""
        lines.append(
            f"| {m.metric_name} | {mean_a_str} | {mean_b_str} | {delta_str} | "
            f"{rel_delta_str} | {n_str} | {ci_str} | {d_str} | {p_adj_str} | "
            f"{improved} | {unchanged} | {worsened} | {note}{constraint_marker} |"
        )

    lines.append("")

    # Performance Table
    if show_performance and result.performance:
        lines.append("## Performance Metrics")
        lines.append(
            "| Metric | A | B | Δ | Rel Δ |"
        )
        lines.append("|---|---:|---:|---:|---:|")
        for p in result.performance:
            val_a = _fmt_float(p.value_a) if p.value_a is not None else "n/a"
            val_b = _fmt_float(p.value_b) if p.value_b is not None else "n/a"
            delta = _fmt_float(p.delta) if p.delta is not None else "n/a"
            rel = f"{p.rel_delta:+.2%}" if p.rel_delta is not None else "n/a"
            lines.append(f"| {p.metric_name} | {val_a} | {val_b} | {delta} | {rel} |")
        lines.append("")

    # Constraints
    if result.constraint_violations:
        lines.append("## Constraint Violations")
        for v in result.constraint_violations:
            lines.append(f"- {v}")
        lines.append("")

    return "\n".join(lines)


# Import math for NaN check in _load_per_case_scores
import math