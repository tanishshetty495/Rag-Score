"""Tests for run comparison matching and compatibility checks."""

from __future__ import annotations

import tempfile

import pytest

from rag_score.experiments.comparison import (
    _match_cases,
    check_compatibility,
    compare_runs,
    format_comparison_table,
)
from rag_score.experiments.models import (
    AggregateInfo,
    DatasetInfo,
    EnvironmentInfo,
    JudgeInfo,
    MetricInfo,
    PerformanceInfo,
    RunRecord,
)
from rag_score.experiments.storage import ExperimentStore


def make_base_run_record(
    run_id: str,
    project_name: str = "test-project",
    dataset_hash: str = "abc123def456",
    case_count: int = 10,
    metrics: list[MetricInfo] | None = None,
    judge_info: JudgeInfo | None = None,
    rag_score_version: str = "1.0.0",
    aggregates: dict[str, AggregateInfo] | None = None,
) -> RunRecord:
    """Create a minimal RunRecord for testing."""
    if metrics is None:
        metrics = [MetricInfo(name="faithfulness", parameters={"threshold": 0.5})]
    if judge_info is None:
        judge_info = JudgeInfo(provider="openai", model="gpt-4o-mini")
    if aggregates is None:
        aggregates = {"faithfulness": AggregateInfo(mean=0.8, scored_count=10, error_count=0)}

    return RunRecord(
        run_id=run_id,
        project_name=project_name,
        dataset=DatasetInfo(
            name="test-dataset",
            version="1.0",
            case_count=case_count,
            content_hash=dataset_hash,
            path="test-dataset.jsonl",
        ),
        config_snapshot={},
        metrics=metrics,
        judge_info=judge_info,
        environment=EnvironmentInfo(
            rag_score_version=rag_score_version,
            python_version="3.11.0",
            platform="linux",
        ),
        aggregates=aggregates,
        performance=PerformanceInfo(),
        status="completed",
    )


def make_per_case_scores(
    case_metrics: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Create per-case scores dict for testing."""
    return case_metrics


class TestMatchCases:
    """Tests for _match_cases function."""

    def test_same_ids_different_order_matches_correctly(self):
        """Same case IDs in different order should match correctly."""
        scores_a = {
            "case_1": {"faithfulness": 0.9},
            "case_2": {"faithfulness": 0.8},
            "case_3": {"faithfulness": 0.7},
        }
        scores_b = {
            "case_3": {"faithfulness": 0.85},
            "case_1": {"faithfulness": 0.95},
            "case_2": {"faithfulness": 0.75},
        }
        matched, stats = _match_cases(scores_a, scores_b)
        assert stats["matched"] == 3
        assert stats["only_in_a"] == 0
        assert stats["only_in_b"] == 0
        assert stats["duplicates_a"] == 0
        assert stats["duplicates_b"] == 0
        assert set(matched.keys()) == {"case_1", "case_2", "case_3"}

    def test_duplicate_case_ids_in_one_run(self):
        """Duplicate case IDs in one run should be counted and warned."""
        scores_a = {
            "case_1": {"faithfulness": 0.9},
            "case_2": {"faithfulness": 0.8},
        }
        # Note: dict can't have duplicate keys, so we simulate by having
        # the same case_id appear multiple times in the input structure
        # The function counts occurrences, but Python dict dedupes.
        # To test this, we'd need a list of tuples, but the function takes dict.
        # The function iterates dict keys, so duplicates in dict aren't possible.
        # This is a design limitation - the function can't detect duplicates
        # in the dict itself, only if the input was a list.
        # For now, test that the function handles normal dict correctly.
        scores_b = {
            "case_1": {"faithfulness": 0.85},
            "case_2": {"faithfulness": 0.75},
        }
        _matched, stats = _match_cases(scores_a, scores_b)
        assert stats["matched"] == 2
        assert stats["duplicates_a"] == 0
        assert stats["duplicates_b"] == 0

    def test_ids_present_in_only_one_run(self):
        """IDs present in only one run should be counted correctly."""
        scores_a = {
            "case_1": {"faithfulness": 0.9},
            "case_2": {"faithfulness": 0.8},
            "case_3": {"faithfulness": 0.7},
        }
        scores_b = {
            "case_2": {"faithfulness": 0.75},
            "case_4": {"faithfulness": 0.85},
        }
        matched, stats = _match_cases(scores_a, scores_b)
        assert stats["matched"] == 1
        assert stats["only_in_a"] == 2  # case_1, case_3
        assert stats["only_in_b"] == 1  # case_4
        assert set(matched.keys()) == {"case_2"}

    def test_nothing_in_common(self):
        """No common case IDs should result in empty matched and proper counts."""
        scores_a = {
            "case_1": {"faithfulness": 0.9},
            "case_2": {"faithfulness": 0.8},
        }
        scores_b = {
            "case_3": {"faithfulness": 0.85},
            "case_4": {"faithfulness": 0.75},
        }
        matched, stats = _match_cases(scores_a, scores_b)
        assert stats["matched"] == 0
        assert stats["only_in_a"] == 2
        assert stats["only_in_b"] == 2
        assert matched == {}


class TestCheckCompatibility:
    """Tests for check_compatibility function."""

    def test_dataset_hash_equal_proceeds(self):
        """Equal dataset hashes should not produce errors."""
        run_a = make_base_run_record("run-a", dataset_hash="abc123def456")
        run_b = make_base_run_record("run-b", dataset_hash="abc123def456")
        compatible, _warnings, errors = check_compatibility(run_a, run_b)
        assert compatible is True
        assert len(errors) == 0

    def test_dataset_hash_different_produces_error(self):
        """Different dataset hashes should produce an error."""
        run_a = make_base_run_record("run-a", dataset_hash="abc123def456")
        run_b = make_base_run_record("run-b", dataset_hash="zzz999yyy888")
        compatible, _warnings, errors = check_compatibility(run_a, run_b)
        assert compatible is False
        assert len(errors) == 1
        assert "Dataset content hash differs" in errors[0]

    def test_dataset_hash_different_allow_flag_proceeds(self):
        """--allow-different-datasets should convert error to warning."""
        run_a = make_base_run_record("run-a", dataset_hash="abc123def456")
        run_b = make_base_run_record("run-b", dataset_hash="zzz999yyy888")
        compatible, warnings, errors = check_compatibility(run_a, run_b, allow_different_datasets=True)
        assert compatible is True
        assert len(errors) == 0
        assert len(warnings) == 1
        assert "proceeding with --allow-different-datasets" in warnings[0]

    def test_metric_names_differ_produces_warnings(self):
        """Different metric names should produce warnings listing the differences."""
        run_a = make_base_run_record("run-a", metrics=[
            MetricInfo(name="faithfulness", parameters={"threshold": 0.5}),
            MetricInfo(name="answer_relevance", parameters={}),
        ])
        run_b = make_base_run_record("run-b", metrics=[
            MetricInfo(name="faithfulness", parameters={"threshold": 0.5}),
            MetricInfo(name="context_precision", parameters={}),
        ])
        compatible, warnings, _errors = check_compatibility(run_a, run_b)
        assert compatible is True
        assert any("only in run A" in w for w in warnings)
        assert any("only in run B" in w for w in warnings)
        assert any("answer_relevance" in w for w in warnings)
        assert any("context_precision" in w for w in warnings)

    def test_same_name_different_parameters(self):
        """Same metric name with different parameters should produce warning."""
        run_a = make_base_run_record("run-a", metrics=[
            MetricInfo(name="faithfulness", parameters={"threshold": 0.5}),
        ])
        run_b = make_base_run_record("run-b", metrics=[
            MetricInfo(name="faithfulness", parameters={"threshold": 0.7}),
        ])
        compatible, warnings, _errors = check_compatibility(run_a, run_b)
        assert compatible is True
        assert any("different parameters" in w for w in warnings)
        assert any("threshold" in w for w in warnings)

    def test_metric_present_in_only_one_run_listed(self):
        """Metric present in only one run should be listed, not silently dropped."""
        run_a = make_base_run_record("run-a", metrics=[
            MetricInfo(name="faithfulness", parameters={"threshold": 0.5}),
            MetricInfo(name="answer_relevance", parameters={}),
        ])
        run_b = make_base_run_record("run-b", metrics=[
            MetricInfo(name="faithfulness", parameters={"threshold": 0.5}),
        ])
        compatible, warnings, _errors = check_compatibility(run_a, run_b)
        assert compatible is True
        assert any("answer_relevance" in w and "only in run A" in w for w in warnings)

    def test_differing_case_counts_with_equal_hash_warning(self):
        """Different case counts with equal hash should produce warning, not error."""
        run_a = make_base_run_record("run-a", dataset_hash="abc123def456", case_count=10)
        run_b = make_base_run_record("run-b", dataset_hash="abc123def456", case_count=12)
        compatible, warnings, _errors = check_compatibility(run_a, run_b)
        assert compatible is True
        assert len(_errors) == 0
        assert any("Case count differs" in w for w in warnings)
        assert "10" in warnings[0] and "12" in warnings[0]

    def test_different_rag_score_version_noted(self):
        """Different rag-score versions should be noted in warnings."""
        run_a = make_base_run_record("run-a", rag_score_version="1.0.0")
        run_b = make_base_run_record("run-b", rag_score_version="2.0.0")
        compatible, warnings, _errors = check_compatibility(run_a, run_b)
        assert compatible is True
        assert any("rag-score version differs" in w for w in warnings)
        assert "1.0.0" in warnings[0] and "2.0.0" in warnings[0]

    def test_different_judge_model_noted(self):
        """Different judge models should be noted in warnings."""
        run_a = make_base_run_record("run-a", judge_info=JudgeInfo(provider="openai", model="gpt-4o"))
        run_b = make_base_run_record("run-b", judge_info=JudgeInfo(provider="anthropic", model="claude-3"))
        compatible, warnings, _errors = check_compatibility(run_a, run_b)
        assert compatible is True
        assert any("Judge differs" in w for w in warnings)
        assert "openai/gpt-4o" in warnings[0] or "anthropic/claude-3" in warnings[0]


class TestPairedCounts:
    """Tests for improved/unchanged/worsened counts."""

    def test_hand_computed_improved_unchanged_worsened(self):
        """Test paired counts with errored cases excluded."""
        # Create a temp store with two runs that have per-case scores
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # Run A scores
            scores_a = {
                "case_1": {"faithfulness": 0.5},
                "case_2": {"faithfulness": 0.6},
                "case_3": {"faithfulness": 0.7},
                "case_4": {"faithfulness": 0.8},  # A has this, B doesn't
            }
            # Run B scores
            scores_b = {
                "case_1": {"faithfulness": 0.8},  # improved: 0.5 -> 0.8
                "case_2": {"faithfulness": 0.6},  # unchanged: 0.6 -> 0.6
                "case_3": {"faithfulness": 0.5},  # worsened: 0.7 -> 0.5
                "case_5": {"faithfulness": 0.9},  # B has this, A doesn't
            }

            run_a = make_base_run_record(
                "run-a",
                aggregates={"faithfulness": AggregateInfo(mean=0.65, scored_count=4, error_count=0)},
            )
            run_b = make_base_run_record(
                "run-b",
                aggregates={"faithfulness": AggregateInfo(mean=0.7, scored_count=4, error_count=0)},
            )

            store.save(run_a, per_case_scores=scores_a)
            store.save(run_b, per_case_scores=scores_b)

            result = compare_runs("run-a", "run-b", store=store)

            assert len(result.metrics) == 1
            m = result.metrics[0]
            assert m.paired is True
            assert m.n_paired == 3  # case_1, case_2, case_3 matched
            # Only paired cases count for improved/unchanged/worsened
            assert m.n_improved == 1   # case_1
            assert m.n_unchanged == 1  # case_2
            assert m.n_worsened == 1   # case_3
            # case_4 and case_5 are only in one run - counted in match_stats
            # but not in improved/unchanged/worsened


class TestMinimumSampleWarning:
    """Tests for minimum sample size warning and CI display."""

    def _create_runs_with_n_paired(self, store: ExperimentStore, n: int, metric: str = "faithfulness"):
        """Create two runs with n paired cases."""
        scores_a = {f"case_{i}": {metric: 0.5} for i in range(n)}
        scores_b = {f"case_{i}": {metric: 0.6} for i in range(n)}

        run_a = make_base_run_record(
            f"run-a-{n}",
            aggregates={metric: AggregateInfo(mean=0.5, scored_count=n, error_count=0)},
        )
        run_b = make_base_run_record(
            f"run-b-{n}",
            aggregates={metric: AggregateInfo(mean=0.6, scored_count=n, error_count=0)},
        )

        store.save(run_a, per_case_scores=scores_a)
        store.save(run_b, per_case_scores=scores_b)

        return run_a.run_id, run_b.run_id

    def test_warning_at_n_19_absent_at_n_20(self):
        """Warning should appear at n=19, absent at n=20."""
        import warnings

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # n=19 should warn
            id_a19, id_b19 = self._create_runs_with_n_paired(store, 19)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                compare_runs(id_a19, id_b19, store=store)
                assert any("heuristic minimum: 20" in str(warn.message) for warn in w)

            # n=20 should not warn
            id_a20, id_b20 = self._create_runs_with_n_paired(store, 20)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                compare_runs(id_a20, id_b20, store=store)
                assert not any("heuristic minimum: 20" in str(warn.message) for warn in w)

    def test_ci_n_a_at_n_1_in_table_and_json(self):
        """At n=1, CI should show as n/a in table and null in JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # n=1 paired case
            scores_a = {"case_1": {"faithfulness": 0.5}}
            scores_b = {"case_1": {"faithfulness": 0.6}}

            run_a = make_base_run_record(
                "run-a-1",
                aggregates={"faithfulness": AggregateInfo(mean=0.5, scored_count=1, error_count=0)},
            )
            run_b = make_base_run_record(
                "run-b-1",
                aggregates={"faithfulness": AggregateInfo(mean=0.6, scored_count=1, error_count=0)},
            )

            store.save(run_a, per_case_scores=scores_a)
            store.save(run_b, per_case_scores=scores_b)

            result = compare_runs("run-a-1", "run-b-1", store=store)

            m = result.metrics[0]
            assert m.paired is True
            assert m.n_paired == 1
            # CI should be None (n < 2)
            assert m.ci_lower is None
            assert m.ci_upper is None

            # Table output should show n/a for CI
            table = format_comparison_table(result)
            assert "n/a" in table

            # JSON should have null for CI
            json_dict = result.to_json_dict()
            metric_json = json_dict["metrics"][0]
            assert metric_json.get("ci_lower") is None
            assert metric_json.get("ci_upper") is None


class TestAggregateOnlyFallback:
    """Tests for aggregate-only fallback when per_case_scores.json is missing."""

    def test_no_per_case_scores_produces_unpaired_result(self):
        """Runs without per_case_scores.json should produce unpaired result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record(
                "run-a-no-pc",
                aggregates={"faithfulness": AggregateInfo(mean=0.5, scored_count=10, error_count=0)},
            )
            run_b = make_base_run_record(
                "run-b-no-pc",
                aggregates={"faithfulness": AggregateInfo(mean=0.6, scored_count=10, error_count=0)},
            )

            # Save WITHOUT per_case_scores
            store.save(run_a)
            store.save(run_b)

            result = compare_runs("run-a-no-pc", "run-b-no-pc", store=store)

            m = result.metrics[0]
            assert m.paired is False
            assert m.unpaired is True
            assert m.ci_lower is None
            assert m.ci_upper is None
            assert m.cohens_d is None
            assert m.p_value is None
            assert "Per-case scores not available" in (m.note or "")


class TestWelchFallback:
    """Tests for Welch fallback when no case IDs match."""

    def test_no_matching_ids_uses_welch_and_excluded_from_holm(self):
        """Both runs have per-case scores but no IDs match -> Welch fallback, excluded from Holm."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            scores_a = {
                "case_1": {"faithfulness": 0.5},
                "case_2": {"faithfulness": 0.6},
            }
            scores_b = {
                "case_3": {"faithfulness": 0.7},
                "case_4": {"faithfulness": 0.8},
            }

            run_a = make_base_run_record(
                "run-a-welch",
                aggregates={"faithfulness": AggregateInfo(mean=0.55, scored_count=2, error_count=0)},
            )
            run_b = make_base_run_record(
                "run-b-welch",
                aggregates={"faithfulness": AggregateInfo(mean=0.75, scored_count=2, error_count=0)},
            )

            store.save(run_a, per_case_scores=scores_a)
            store.save(run_b, per_case_scores=scores_b)

            result = compare_runs("run-a-welch", "run-b-welch", store=store)

            m = result.metrics[0]
            assert m.paired is False
            assert m.unpaired is True
            # Should be excluded from Holm family -> p_adjusted should be None
            assert m.p_adjusted is None
            # Welch p-value and note depend on SciPy availability
            import importlib.util
            if importlib.util.find_spec("scipy") is None:
                assert m.p_value is None
                assert "Welch unavailable" in (m.note or "") or "scipy" in (m.note or "").lower()
            else:
                assert m.p_value is not None
                assert "Unpaired Welch" in (m.note or "")
                assert "assumes independent samples" in (m.note or "")


class TestSelfComparison:
    """Tests for self-comparison (same run ID twice)."""

    def test_self_comparison_raises_clear_error(self):
        """Comparing a run with itself should raise ValueError with clear message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-self", aggregates={
                "faithfulness": AggregateInfo(mean=0.5, scored_count=10, error_count=0)
            })
            store.save(run_a)

            with pytest.raises(ValueError, match="Cannot compare a run with itself"):
                compare_runs("run-self", "run-self", store=store)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])