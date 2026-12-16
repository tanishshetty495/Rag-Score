"""Tests for rag_score.experiments.statistics module."""

from __future__ import annotations

import json

import pytest

from rag_score.experiments.comparison import _sanitize_for_json
from rag_score.experiments.statistics import (
    bootstrap_ci_paired_diff,
    cohen_d_paired,
    compare_paired,
    holm_bonferroni,
    paired_permutation_test,
    welch_t_test_unpaired,
)


class TestCohenDPaired:
    """Tests for Cohen's d_z (paired)."""

    def test_known_example(self):
        # diffs = [1.0, 2.0, 3.0]
        # mean = 2.0
        # variance (ddof=1) = ((1-2)^2 + (2-2)^2 + (3-2)^2) / 2 = (1 + 0 + 1) / 2 = 1.0
        # std = 1.0
        # d_z = 2.0 / 1.0 = 2.0
        diffs = [1.0, 2.0, 3.0]
        result = cohen_d_paired(diffs)
        assert result == 2.0

    def test_zero_variance_returns_none(self):
        diffs = [5.0, 5.0, 5.0]
        result = cohen_d_paired(diffs)
        assert result is None

    def test_n_lt_2_returns_none(self):
        assert cohen_d_paired([]) is None
        assert cohen_d_paired([1.0]) is None


class TestPairedPermutationTest:
    """Tests for sign-flip permutation test."""

    def test_exact_small_n(self):
        # diffs = [1, 2, 3], n=3
        # All 8 sign combinations (sums):
        # +1+2+3 = 6
        # +1+2-3 = 0
        # +1-2+3 = 2
        # +1-2-3 = -4
        # -1+2+3 = 4
        # -1+2-3 = -2
        # -1-2+3 = 0
        # -1-2-3 = -6
        # observed = 6, |observed| = 6
        # extreme: |sum| >= 6 -> sums 6 and -6 -> 2 out of 8 = 0.25
        diffs = [1.0, 2.0, 3.0]
        p_value, method = paired_permutation_test(diffs, seed=42)
        assert method == "permutation_exact"
        assert p_value == 0.25

    def test_exact_mixed_signs(self):
        # diffs = [1, -2, 3], n=3
        # observed = 1 - 2 + 3 = 2, |observed| = 2
        # 8 combinations:
        # +1-2+3 = 2
        # +1-2-3 = -4
        # +1+2+3 = 6
        # +1+2-3 = 0
        # -1-2+3 = 0
        # -1-2-3 = -6
        # -1+2+3 = 4
        # -1+2-3 = -2
        # |sum| >= 2: 2, -4, 6, -6, 4, -2 -> 6 out of 8 = 0.75
        diffs = [1.0, -2.0, 3.0]
        p_value, method = paired_permutation_test(diffs, seed=42)
        assert method == "permutation_exact"
        assert p_value == 0.75

    def test_p_never_zero(self):
        # Even with all same-sign differences, +1 correction ensures p > 0
        diffs = [1.0] * 25  # n > 20, uses Monte Carlo
        p_value, method = paired_permutation_test(diffs, seed=42, n_resamples=1000)
        assert p_value > 0.0
        assert method.startswith("permutation_mc")

    def test_empty_diffs_returns_one(self):
        p_value, method = paired_permutation_test([], seed=42)
        assert p_value == 1.0
        assert method == "permutation_exact"

    def test_exact_vs_monte_carlo_boundary(self):
        # n=20 uses exact
        diffs_20 = [1.0] * 20
        _p_exact, method_exact = paired_permutation_test(diffs_20, seed=42)
        assert method_exact == "permutation_exact"

        # n=21 uses Monte Carlo
        diffs_21 = [1.0] * 21
        _p_mc, method_mc = paired_permutation_test(diffs_21, seed=42, n_resamples=10000)
        assert method_mc.startswith("permutation_mc")

    def test_monte_carlo_reproducible(self):
        diffs = [0.5, -0.3, 0.8, 1.2, -0.7, 0.4, 0.9, -0.2, 0.6, 1.1,
                 -0.5, 0.3, -0.8, 0.7, -1.0, 0.2, -0.4, 0.1, -0.6, 0.9,
                 1.5]  # n=21
        p1, _ = paired_permutation_test(diffs, seed=123, n_resamples=5000)
        p2, _ = paired_permutation_test(diffs, seed=123, n_resamples=5000)
        assert p1 == p2  # same seed -> identical

    def test_different_seeds_can_differ(self):
        diffs = [0.5] * 25
        p1, _ = paired_permutation_test(diffs, seed=1, n_resamples=5000)
        p2, _ = paired_permutation_test(diffs, seed=2, n_resamples=5000)
        # With different seeds, results may differ (not guaranteed, but likely)
        # Just verify they're valid probabilities
        assert 0.0 < p1 <= 1.0
        assert 0.0 < p2 <= 1.0


class TestBootstrapCIPairedDiff:
    """Tests for percentile bootstrap CI."""

    def test_reproducible_same_seed(self):
        diffs = [0.1, 0.2, -0.1, 0.3, 0.0, -0.2, 0.15, 0.05]
        ci1 = bootstrap_ci_paired_diff(diffs, seed=42, n_resamples=1000)
        ci2 = bootstrap_ci_paired_diff(diffs, seed=42, n_resamples=1000)
        assert ci1 == ci2

    def test_different_seeds_can_differ(self):
        diffs = [0.1, 0.2, -0.1, 0.3, 0.0, -0.2, 0.15, 0.05]
        ci1 = bootstrap_ci_paired_diff(diffs, seed=1, n_resamples=1000)
        ci2 = bootstrap_ci_paired_diff(diffs, seed=2, n_resamples=1000)
        # Different seeds -> may differ
        # Just verify they're valid intervals
        assert ci1[0] <= ci1[1]
        assert ci2[0] <= ci2[1]

    def test_all_zero_diffs_degenerate_interval(self):
        diffs = [0.0, 0.0, 0.0, 0.0]
        ci_lower, ci_upper = bootstrap_ci_paired_diff(diffs, seed=42, n_resamples=1000)
        assert ci_lower == 0.0
        assert ci_upper == 0.0

    def test_n_lt_2_returns_none(self):
        # n < 2 cannot support a CI
        assert bootstrap_ci_paired_diff([], seed=42) == (None, None)
        assert bootstrap_ci_paired_diff([1.0], seed=42) == (None, None)

    def test_confidence_level(self):
        diffs = [0.1, 0.2, -0.1, 0.3, 0.0, -0.2, 0.15, 0.05]
        ci_90 = bootstrap_ci_paired_diff(diffs, confidence=0.90, seed=42, n_resamples=1000)
        ci_95 = bootstrap_ci_paired_diff(diffs, confidence=0.95, seed=42, n_resamples=1000)
        ci_99 = bootstrap_ci_paired_diff(diffs, confidence=0.99, seed=42, n_resamples=1000)
        # Wider confidence -> wider interval
        assert ci_90[1] - ci_90[0] <= ci_95[1] - ci_95[0] <= ci_99[1] - ci_99[0]


class TestHolmBonferroni:
    """Tests for Holm-Bonferroni correction."""

    def test_hand_computed_example(self):
        # p = [0.01, 0.04, 0.03], m = 3
        # Sorted: (0.01, idx0), (0.03, idx2), (0.04, idx1)
        # rank 0: 0.01 * 3 = 0.03
        # rank 1: 0.03 * 2 = 0.06
        # rank 2: 0.04 * 1 = 0.04 -> but monotonicity: max(0.04, 0.06) = 0.06
        # Original order: idx0=0.03, idx1=0.06, idx2=0.06
        p_values = [0.01, 0.04, 0.03]
        adjusted = holm_bonferroni(p_values)
        assert adjusted == [0.03, 0.06, 0.06]

    def test_monotonicity_enforced(self):
        # p = [0.001, 0.1, 0.05], m = 3
        # Sorted: 0.001*3=0.003, 0.05*2=0.1, 0.1*1=0.1
        # Monotonicity: 0.003, 0.1, 0.1
        p_values = [0.001, 0.1, 0.05]
        adjusted = holm_bonferroni(p_values)
        # Original indices: 0->0.003, 1->0.1, 2->0.1
        assert adjusted == [0.003, 0.1, 0.1]
        # Check non-decreasing in sorted order
        sorted_adj = sorted(adjusted)
        for i in range(1, len(sorted_adj)):
            assert sorted_adj[i] >= sorted_adj[i - 1]

    def test_capped_at_one(self):
        p_values = [0.5, 0.6, 0.7]
        adjusted = holm_bonferroni(p_values)
        # 0.5*3=1.5->1.0, 0.6*2=1.2->1.0, 0.7*1=0.7->0.7 (then monotonic -> 1.0)
        assert all(a <= 1.0 for a in adjusted)
        assert adjusted == [1.0, 1.0, 1.0]

    def test_original_order_preserved(self):
        # Verify output order matches input order
        p_values = [0.04, 0.01, 0.03]
        adjusted = holm_bonferroni(p_values)
        # Sorted: (0.01, idx1), (0.03, idx2), (0.04, idx0)
        # Adjusted: idx1=0.03, idx2=0.06, idx0=0.06
        # Output order: idx0, idx1, idx2 -> [0.06, 0.03, 0.06]
        assert adjusted == [0.06, 0.03, 0.06]

    def test_empty_returns_empty(self):
        assert holm_bonferroni([]) == []

    def test_single_value(self):
        assert holm_bonferroni([0.04]) == [0.04]
        assert holm_bonferroni([0.5]) == [0.5]


class TestWelchTTest:
    """Tests for Welch's t-test (unpaired)."""

    def test_raises_import_error_without_scipy(self):
        # This test ensures the function raises ImportError when scipy is not available
        # We can't easily mock scipy import here, but we can verify the function exists
        # and has the right signature by checking it raises the expected error
        try:
            import scipy  # noqa: F401
            pytest.skip("scipy is installed, skipping import error test")
        except ImportError:
            with pytest.raises(ImportError, match="scipy required"):
                welch_t_test_unpaired([1.0, 2.0], [1.0, 2.0])

    @pytest.mark.skipif(
        "scipy" not in {p.name for p in __import__("pkgutil").iter_modules()},
        reason="scipy not installed"
    )
    def test_cross_check_with_scipy(self):
        """If scipy is available, cross-check t and p values."""
        from scipy import stats

        scores_a = [1.0, 2.0, 3.0, 4.0, 5.0]
        scores_b = [2.0, 3.0, 4.0, 5.0, 6.0]

        result = welch_t_test_unpaired(scores_a, scores_b)
        _t_stat_scipy, p_scipy = stats.ttest_ind(scores_a, scores_b, equal_var=False)

        # Note: our function doesn't return t_stat, only p_value
        assert abs(result["p_value"] - p_scipy) < 1e-10

    def test_raises_on_small_samples(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            pytest.skip("scipy not installed")
        with pytest.raises(ValueError, match="at least 2 samples"):
            welch_t_test_unpaired([1.0], [1.0, 2.0])


class TestComparePaired:
    """Tests for the full compare_paired function (delta math)."""

    def test_absolute_delta(self):
        scores_a = [1.0, 2.0, 3.0]
        scores_b = [2.0, 3.0, 4.0]
        result = compare_paired(scores_a, scores_b, seed=42)
        # mean_a = 2.0, mean_b = 3.0, delta = 1.0
        assert result["delta"] == 1.0

    def test_relative_delta(self):
        scores_a = [1.0, 2.0, 3.0]
        scores_b = [2.0, 3.0, 4.0]
        result = compare_paired(scores_a, scores_b, seed=42)
        # mean_a = 2.0, delta = 1.0, rel_delta = 1.0 / 2.0 = 0.5
        assert result["rel_delta"] == 0.5

    def test_relative_delta_none_when_a_zero(self):
        scores_a = [0.0, 0.0, 0.0]
        scores_b = [1.0, 1.0, 1.0]
        result = compare_paired(scores_a, scores_b, seed=42)
        # mean_a = 0.0 -> rel_delta = None
        assert result["rel_delta"] is None


class TestSanitizeForJson:
    """Tests for _sanitize_for_json helper."""

    def test_nan_becomes_none(self):
        obj = {"a": float("nan")}
        sanitized = _sanitize_for_json(obj)
        assert sanitized == {"a": None}

    def test_inf_becomes_none(self):
        obj = {"a": float("inf"), "b": float("-inf")}
        sanitized = _sanitize_for_json(obj)
        assert sanitized == {"a": None, "b": None}

    def test_recursive_in_nested_dict(self):
        obj = {"outer": {"inner": float("nan")}}
        sanitized = _sanitize_for_json(obj)
        assert sanitized == {"outer": {"inner": None}}

    def test_recursive_in_list(self):
        obj = [1.0, float("nan"), {"x": float("inf")}]
        sanitized = _sanitize_for_json(obj)
        assert sanitized == [1.0, None, {"x": None}]

    def test_tuple_handled(self):
        obj = (1.0, float("nan"))
        sanitized = _sanitize_for_json(obj)
        assert sanitized == (1.0, None)

    def test_json_dumps_succeeds_with_allow_nan_false(self):
        obj = {"a": float("nan"), "b": float("inf"), "c": float("-inf"), "d": [1.0, float("nan")]}
        sanitized = _sanitize_for_json(obj)
        # This should not raise
        json_str = json.dumps(sanitized, allow_nan=False)
        assert json_str == '{"a": null, "b": null, "c": null, "d": [1.0, null]}'

    def test_normal_values_unchanged(self):
        obj = {"a": 1.0, "b": "string", "c": [1, 2, 3], "d": {"e": 4.0}}
        sanitized = _sanitize_for_json(obj)
        assert sanitized == obj


if __name__ == "__main__":
    pytest.main([__file__, "-q"])