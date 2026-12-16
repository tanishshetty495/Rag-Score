"""Statistical functions for run comparison.

This module provides:
- Paired permutation test (exact for n <= 20, Monte Carlo with +1 correction otherwise)
- Percentile bootstrap CI for mean paired difference (deterministic seed)
- Cohen's d_z for paired data (mean_diff / sample_std_diff with ddof=1)
- Holm-Bonferroni correction (step-down, monotonic, capped at 1)

All randomness uses random.Random(seed) for reproducibility.
No NumPy or SciPy dependencies (pure Python).
"""

from __future__ import annotations

import math
import random
from typing import Any


def _validate_paired_samples(
    scores_a: list[float], scores_b: list[float]
) -> tuple[list[float], int]:
    """Validate and compute paired differences.

    Args:
        scores_a: Scores from run A (baseline)
        scores_b: Scores from run B (candidate)

    Returns:
        Tuple of (differences_list, n_paired)

    Raises:
        ValueError: If lengths differ or no valid pairs
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"Paired analysis requires equal-length samples: "
            f"len(A)={len(scores_a)}, len(B)={len(scores_b)}"
        )

    diffs = []
    for a, b in zip(scores_a, scores_b):
        if a is not None and b is not None:
            # Check for NaN
            if isinstance(a, float) and math.isnan(a):
                continue
            if isinstance(b, float) and math.isnan(b):
                continue
            diffs.append(b - a)

    if not diffs:
        raise ValueError("No valid paired differences (all NaN or None)")

    return diffs, len(diffs)


def cohen_d_paired(diffs: list[float]) -> float | None:
    """Compute Cohen's d_z for paired data.

    Formula: d_z = mean(diff) / sample_std(diff) with ddof=1

    Args:
        diffs: List of paired differences (B - A)

    Returns:
        Cohen's d_z, or None if n < 2 or zero variance
    """
    n = len(diffs)
    if n < 2:
        return None

    mean_diff = sum(diffs) / n
    # Sample standard deviation with ddof=1
    variance = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    if variance <= 0:
        return None  # Zero variance

    std_diff = math.sqrt(variance)
    return mean_diff / std_diff


def paired_permutation_test(
    diffs: list[float],
    seed: int = 42,
    n_resamples: int = 10_000,
) -> tuple[float, str]:
    """Two-sided sign-flip permutation test on paired differences.

    For n <= 20: exact enumeration of all 2^n sign flips.
    For n > 20: Monte Carlo with +1 correction (p never 0).

    Args:
        diffs: List of paired differences (B - A)
        seed: Random seed for reproducibility
        n_resamples: Number of Monte Carlo resamples (ignored for n <= 20)

    Returns:
        Tuple of (p_value, method_name)
    """
    n = len(diffs)
    if n == 0:
        return 1.0, "permutation_exact"

    observed_sum = sum(diffs)
    abs_observed = abs(observed_sum)

    # Exact enumeration for small n
    if n <= 20:
        # Total possible sign combinations = 2^n
        # We count how many have |sum| >= |observed_sum|
        count_extreme = 0
        total = 1 << n  # 2^n

        # Iterate over all sign combinations
        for mask in range(total):
            # Compute sum with signs flipped according to mask
            s: float = 0.0
            for i, d in enumerate(diffs):
                if (mask >> i) & 1:
                    s -= d  # flip sign
                else:
                    s += d
            if abs(s) >= abs_observed:
                count_extreme += 1

        p_value = count_extreme / total
        return p_value, "permutation_exact"

    # Monte Carlo for larger n
    rng = random.Random(seed)
    count_extreme = 1  # +1 correction: include observed in null
    total = 1 + n_resamples

    for _ in range(n_resamples):
        s_val: float = 0.0
        for d in diffs:
            if rng.random() < 0.5:
                s_val -= d
            else:
                s_val += d
        if abs(s_val) >= abs_observed:
            count_extreme += 1

    p_value = count_extreme / total
    return p_value, f"permutation_mc(n={n_resamples})"


def bootstrap_ci_paired_diff(
    diffs: list[float],
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI for the mean paired difference.

    Uses random.Random(seed) for reproducibility across platforms.

    Args:
        diffs: List of paired differences (B - A)
        confidence: Confidence level (default 0.95)
        n_resamples: Number of bootstrap resamples (default 10,000)
        seed: Random seed (default 42)

    Returns:
        Tuple of (ci_lower, ci_upper), or (None, None) if n < 2
    """
    n = len(diffs)
    if n < 2:
        return (None, None)

    rng = random.Random(seed)

    bootstrap_means = []
    for _ in range(n_resamples):
        # Resample with replacement
        sample = [rng.choice(diffs) for _ in range(n)]
        bootstrap_means.append(sum(sample) / n)

    bootstrap_means.sort()
    alpha = 1.0 - confidence
    lower_idx = math.floor((alpha / 2) * n_resamples)
    upper_idx = math.ceil((1 - alpha / 2) * n_resamples) - 1

    # Clamp indices
    lower_idx = max(0, min(lower_idx, n_resamples - 1))
    upper_idx = max(0, min(upper_idx, n_resamples - 1))

    return bootstrap_means[lower_idx], bootstrap_means[upper_idx]


def holm_bonferroni(
    p_values: list[float],
    alpha: float = 0.05,
) -> list[float]:
    """Holm-Bonferroni step-down correction.

    Args:
        p_values: List of raw p-values (one per tested metric)
        alpha: Family-wise error rate (default 0.05)

    Returns:
        List of adjusted p-values (capped at 1.0, monotonic non-decreasing
        in order of increasing raw p-value)

    Note:
        Family = tested quality metrics only (not latency or cost).
        Step-down procedure with monotonicity enforcement.
    """
    m = len(p_values)
    if m == 0:
        return []

    # Pair each p-value with its original index
    indexed = [(p, i) for i, p in enumerate(p_values)]
    # Sort by p-value ascending
    indexed.sort(key=lambda x: x[0])

    adjusted = [0.0] * m
    for rank, (p, orig_idx) in enumerate(indexed):
        # Step-down: multiply by (m - rank)
        adj = p * (m - rank)
        adjusted[orig_idx] = min(adj, 1.0)

    # Enforce monotonicity in order of increasing raw p-value (the indexed order)
    max_so_far = 0.0
    for _, orig_idx in indexed:
        max_so_far = max(max_so_far, adjusted[orig_idx])
        adjusted[orig_idx] = min(max_so_far, 1.0)

    return adjusted


def compare_paired(
    scores_a: list[float],
    scores_b: list[float],
    confidence: float = 0.95,
    n_bootstrap: int = 10_000,
    n_permutation: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Full paired comparison between two score lists.

    Args:
        scores_a: Baseline scores (run A)
        scores_b: Candidate scores (run B)
        confidence: Confidence level for CI
        n_bootstrap: Bootstrap resamples for CI
        n_permutation: Permutation test resamples (for n > 20)
        seed: Random seed for reproducibility

    Returns:
        Dict with: n, mean_a, mean_b, delta, rel_delta, diffs,
                   ci_lower, ci_upper, cohens_d, p_value, p_method,
                   n_improved, n_unchanged, n_worsened
    """
    diffs, n = _validate_paired_samples(scores_a, scores_b)

    mean_a = sum(scores_a) / len(scores_a) if scores_a else 0.0
    mean_b = sum(scores_b) / len(scores_b) if scores_b else 0.0
    delta = mean_b - mean_a
    rel_delta = delta / mean_a if mean_a != 0 else None

    ci_lower, ci_upper = bootstrap_ci_paired_diff(
        diffs, confidence=confidence, n_resamples=n_bootstrap, seed=seed
    )

    cohens_d = cohen_d_paired(diffs)
    p_value, p_method = paired_permutation_test(
        diffs, seed=seed, n_resamples=n_permutation
    )

    n_improved = sum(1 for d in diffs if d > 0)
    n_worsened = sum(1 for d in diffs if d < 0)
    n_unchanged = sum(1 for d in diffs if d == 0)

    return {
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "rel_delta": rel_delta,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "cohens_d": cohens_d,
        "p_value": p_value,
        "p_method": p_method,
        "n_improved": n_improved,
        "n_unchanged": n_unchanged,
        "n_worsened": n_worsened,
        "method": "paired",
    }


def welch_t_test_unpaired(
    scores_a: list[float],
    scores_b: list[float],
) -> dict[str, Any]:
    """Unpaired Welch's t-test (requires scipy).

    This is a placeholder that raises ImportError if scipy unavailable.
    The actual implementation uses scipy.stats.ttest_ind with equal_var=False.

    Args:
        scores_a: Baseline scores
        scores_b: Candidate scores

    Returns:
        Dict with unpaired test results

    Raises:
        ImportError: If scipy is not available
        ValueError: If samples too small
    """
    try:
        from scipy import stats
    except ImportError:
        raise ImportError("scipy required for unpaired Welch's t-test")

    if len(scores_a) < 2 or len(scores_b) < 2:
        raise ValueError("Unpaired test requires at least 2 samples per group")

    mean_a = sum(scores_a) / len(scores_a)
    mean_b = sum(scores_b) / len(scores_b)
    delta = mean_b - mean_a
    rel_delta = delta / mean_a if mean_a != 0 else None

    _t_stat, p_value = stats.ttest_ind(scores_a, scores_b, equal_var=False)

    return {
        "n_a": len(scores_a),
        "n_b": len(scores_b),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "rel_delta": rel_delta,
        "p_value": p_value,
        "p_method": "welch_t_test",
        "method": "unpaired",
        "note": "Unpaired Welch's t-test (assumes independent samples, unequal variance)",
    }