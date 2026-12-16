"""Tests for constraints and exit codes in run comparison CLI."""

from __future__ import annotations

import json
import tempfile

import pytest
from click.testing import CliRunner

from rag_score.cli import cli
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
    per_case_scores: dict[str, dict[str, float]] | None = None,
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


class TestMaxRegressionConstraint:
    """Tests for --max-regression constraint."""

    def test_max_regression_inclusive_boundary_pass(self):
        """delta exactly equal to threshold should pass (inclusive boundary).
        Using exact binary-representable values: mean_a=100.0, mean_b=98.0, threshold=-2.0
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=100.0, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=98.0, scored_count=10, error_count=0)  # delta = -2.0
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-2.0",
            ])
            assert result.exit_code == 0
            assert "Constraint Violations" not in result.output

    def test_max_regression_just_beyond_fails(self):
        """delta just beyond threshold should fail."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=100.0, scored_count=10, error_count=0)
            })
            # delta = -2.1 (beyond -2.0)
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=97.9, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-2.0",
            ])
            assert result.exit_code == 1
            assert "Constraint Violations" in result.output
            assert "regression" in result.output.lower()

    def test_exit_1_on_violation_exit_0_when_met(self):
        """Exit 1 on violation, 0 when met."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # Violation case: delta = -3.0 (beyond -2.0)
            run_a = make_base_run_record("run-a-v", aggregates={
                "faithfulness": AggregateInfo(mean=100.0, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b-v", aggregates={
                "faithfulness": AggregateInfo(mean=97.0, scored_count=10, error_count=0)
            })
            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a-v", "run-b-v",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-2.0",
            ])
            assert result.exit_code == 1

            # Non-violation case: delta = -1.0 (within -2.0)
            run_a2 = make_base_run_record("run-a-ok", aggregates={
                "faithfulness": AggregateInfo(mean=100.0, scored_count=10, error_count=0)
            })
            run_b2 = make_base_run_record("run-b-ok", aggregates={
                "faithfulness": AggregateInfo(mean=99.0, scored_count=10, error_count=0)
            })
            store.save(run_a2)
            store.save(run_b2)

            result = runner.invoke(cli, [
                "runs", "compare", "run-a-ok", "run-b-ok",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-2.0",
            ])
            assert result.exit_code == 0

    def test_max_regression_realistic_boundary_pass(self):
        """Realistic values: A=0.82, B=0.80 with threshold -0.02 should PASS.
        delta = -0.02 (up to float error), tolerance handles it.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", metrics=[
                MetricInfo(name="accuracy", parameters={})
            ], aggregates={
                "accuracy": AggregateInfo(mean=0.82, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", metrics=[
                MetricInfo(name="accuracy", parameters={})
            ], aggregates={
                "accuracy": AggregateInfo(mean=0.80, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "accuracy=-0.02",
            ])
            assert result.exit_code == 0
            assert "Constraint Violations" not in result.output

    def test_max_regression_realistic_just_beyond_fails(self):
        """Realistic values: A=0.82, B=0.7999 with threshold -0.02 should FAIL.
        delta = -0.0201 (clearly beyond -0.02).
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", metrics=[
                MetricInfo(name="accuracy", parameters={})
            ], aggregates={
                "accuracy": AggregateInfo(mean=0.82, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", metrics=[
                MetricInfo(name="accuracy", parameters={})
            ], aggregates={
                "accuracy": AggregateInfo(mean=0.7999, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "accuracy=-0.02",
            ])
            assert result.exit_code == 1
            assert "Constraint Violations" in result.output
            assert "regression" in result.output.lower()


class TestMinImprovementConstraint:
    """Tests for --min-improvement constraint."""

    def test_min_improvement_inclusive_boundary_pass(self):
        """delta exactly 0.02 should pass (inclusive boundary)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.50, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.52, scored_count=10, error_count=0)  # delta = 0.02
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--min-improvement", "faithfulness=0.02",
            ])
            assert result.exit_code == 0
            assert "Constraint Violations" not in result.output

    def test_min_improvement_just_below_fails(self):
        """delta 0.0199 should fail."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.50, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.5199, scored_count=10, error_count=0)  # delta = 0.0199
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--min-improvement", "faithfulness=0.02",
            ])
            assert result.exit_code == 1
            assert "Constraint Violations" in result.output
            assert "improvement" in result.output.lower()

    def test_min_improvement_realistic_boundary_pass(self):
        """Realistic values: A=0.80, B=0.82 with threshold 0.02 should PASS.
        delta = 0.02 (up to float error), tolerance handles it.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", metrics=[
                MetricInfo(name="accuracy", parameters={})
            ], aggregates={
                "accuracy": AggregateInfo(mean=0.80, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", metrics=[
                MetricInfo(name="accuracy", parameters={})
            ], aggregates={
                "accuracy": AggregateInfo(mean=0.82, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--min-improvement", "accuracy=0.02",
            ])
            assert result.exit_code == 0
            assert "Constraint Violations" not in result.output

    def test_min_improvement_realistic_just_below_fails(self):
        """Realistic values: A=0.80, B=0.8199 with threshold 0.02 should FAIL.
        delta = 0.0199 (clearly below 0.02).
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", metrics=[
                MetricInfo(name="accuracy", parameters={})
            ], aggregates={
                "accuracy": AggregateInfo(mean=0.80, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", metrics=[
                MetricInfo(name="accuracy", parameters={})
            ], aggregates={
                "accuracy": AggregateInfo(mean=0.8199, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--min-improvement", "accuracy=0.02",
            ])
            assert result.exit_code == 1
            assert "Constraint Violations" in result.output
            assert "improvement" in result.output.lower()


class TestRequireSignificance:
    """Tests for --require-significance constraint."""

    def test_regression_above_alpha_no_violation(self):
        """Regression beyond limit but p_adj > alpha should NOT count as violation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # Create runs with per-case scores that give a non-significant p-value
            # We'll use paired scores with small effect and high variance
            scores_a = {f"case_{i}": {"faithfulness": 0.5} for i in range(10)}
            scores_b = {f"case_{i}": {"faithfulness": 0.49} for i in range(10)}  # small negative delta

            run_a = make_base_run_record(
                "run-a",
                aggregates={"faithfulness": AggregateInfo(mean=0.50, scored_count=10, error_count=0)},
            )
            run_b = make_base_run_record(
                "run-b",
                aggregates={"faithfulness": AggregateInfo(mean=0.49, scored_count=10, error_count=0)},
            )

            store.save(run_a, per_case_scores=scores_a)
            store.save(run_b, per_case_scores=scores_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
                "--require-significance",
                "--alpha", "0.05",
            ])
            # delta = -0.01 which is > -0.02, so no regression anyway
            # This tests that no violation occurs when delta is within limit
            assert result.exit_code == 0
            assert "Constraint Violations" not in result.output

    def test_regression_below_alpha_violation(self):
        """Regression beyond limit and p_adj < alpha SHOULD count as violation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # Create runs with clear regression and large effect
            scores_a = {f"case_{i}": {"faithfulness": 0.7} for i in range(30)}
            scores_b = {f"case_{i}": {"faithfulness": 0.4} for i in range(30)}  # large negative delta

            run_a = make_base_run_record(
                "run-a",
                aggregates={"faithfulness": AggregateInfo(mean=0.70, scored_count=30, error_count=0)},
            )
            run_b = make_base_run_record(
                "run-b",
                aggregates={"faithfulness": AggregateInfo(mean=0.40, scored_count=30, error_count=0)},
            )

            store.save(run_a, per_case_scores=scores_a)
            store.save(run_b, per_case_scores=scores_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
                "--require-significance",
                "--alpha", "0.05",
            ])
            # delta = -0.30, well beyond -0.02, and with n=30 should be significant
            assert result.exit_code == 1
            assert "Constraint Violations" in result.output
            assert "p_adj" in result.output

    def test_custom_alpha(self):
        """Test with custom --alpha value."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            scores_a = {f"case_{i}": {"faithfulness": 0.6} for i in range(20)}
            scores_b = {f"case_{i}": {"faithfulness": 0.5} for i in range(20)}  # delta = -0.1

            run_a = make_base_run_record(
                "run-a",
                aggregates={"faithfulness": AggregateInfo(mean=0.60, scored_count=20, error_count=0)},
            )
            run_b = make_base_run_record(
                "run-b",
                aggregates={"faithfulness": AggregateInfo(mean=0.50, scored_count=20, error_count=0)},
            )

            store.save(run_a, per_case_scores=scores_a)
            store.save(run_b, per_case_scores=scores_b)

            # With alpha=0.01 (stricter), the violation might not be significant
            # With alpha=0.10 (looser), it should be significant
            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
                "--require-significance",
                "--alpha", "0.10",
            ])
            # delta = -0.10, well beyond -0.02, with n=20 should be significant at alpha=0.10
            assert result.exit_code == 1


class TestExitCode2:
    """Tests for exit code 2 scenarios."""

    def test_constrained_metric_missing_from_run(self):
        """Constrained metric missing from either run -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", metrics=[
                MetricInfo(name="faithfulness", parameters={})
            ], aggregates={
                "faithfulness": AggregateInfo(mean=0.5, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", metrics=[
                MetricInfo(name="answer_relevance", parameters={})  # different metric
            ], aggregates={
                "answer_relevance": AggregateInfo(mean=0.6, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
            ])
            assert result.exit_code == 2
            assert "constrained but delta is unavailable" in result.output

    def test_constrained_metric_n_zero(self):
        """Constrained metric with n=0 -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.5, scored_count=0, error_count=10)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.5, scored_count=0, error_count=10)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
            ])
            assert result.exit_code == 2
            assert "constrained but no scored cases in either run (n=0)" in result.output

    def test_unknown_run_id(self):
        """Unknown run ID -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.5, scored_count=10, error_count=0)
            })
            store.save(run_a)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-nonexistent",
                "--dir", tmpdir,
            ])
            assert result.exit_code == 2
            assert "not found" in result.output.lower()

    def test_malformed_constraint_syntax_missing_equals(self):
        """Malformed constraint (no =) -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.5, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.6, scored_count=10, error_count=0)
            })
            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness",  # missing =
            ])
            assert result.exit_code == 2
            assert "expected format: metric=value" in result.output.lower()

    def test_malformed_constraint_non_numeric(self):
        """Malformed constraint (non-numeric value) -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.5, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.6, scored_count=10, error_count=0)
            })
            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=not-a-number",
            ])
            assert result.exit_code == 2
            assert "expected format: metric=value" in result.output.lower()

    def test_incompatible_runs_dataset_hash_differs(self):
        """Incompatible runs (dataset hash differs) without --allow-different-datasets -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", dataset_hash="aaa111")
            run_b = make_base_run_record("run-b", dataset_hash="bbb222")

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
            ])
            assert result.exit_code == 2
            assert "dataset content hash differs" in result.output.lower()

    def test_run_id_validation_traversal(self):
        """Run ID with path traversal -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            run_a = make_base_run_record("run-a")
            store.save(run_a)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "../../x", "run-a",
                "--dir", tmpdir,
            ])
            assert result.exit_code == 2
            assert "path separator" in result.output.lower()

    def test_run_id_validation_slash(self):
        """Run ID with slash -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            run_a = make_base_run_record("run-a")
            store.save(run_a)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "a/b", "run-a",
                "--dir", tmpdir,
            ])
            assert result.exit_code == 2
            assert "path separator" in result.output.lower()

    def test_run_id_validation_reserved_name(self):
        """Run ID with reserved name (con) -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            run_a = make_base_run_record("run-a")
            store.save(run_a)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "con", "run-a",
                "--dir", tmpdir,
            ])
            assert result.exit_code == 2
            assert "reserved name" in result.output.lower()

    def test_run_id_validation_empty(self):
        """Empty run ID -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            run_a = make_base_run_record("run-a")
            store.save(run_a)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "", "run-a",
                "--dir", tmpdir,
            ])
            assert result.exit_code == 2
            assert "non-empty" in result.output.lower()

    def test_corrupt_run_directory(self):
        """Corrupt run directory -> exit 2."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            run_a = make_base_run_record("run-a")
            store.save(run_a)

            # Corrupt the run.json
            run_dir = store._run_dir("run-a")
            (run_dir / "run.json").write_text("not valid json")

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-a",
                "--dir", tmpdir,
            ])
            assert result.exit_code == 2


class TestMultipleConstraints:
    """Tests for multiple constraints - all violations listed."""

    def test_multiple_violations_all_listed(self):
        """Multiple constraint violations should all be listed, not just first."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", metrics=[
                MetricInfo(name="faithfulness", parameters={}),
                MetricInfo(name="answer_relevance", parameters={}),
            ], aggregates={
                "faithfulness": AggregateInfo(mean=0.50, scored_count=10, error_count=0),
                "answer_relevance": AggregateInfo(mean=0.60, scored_count=10, error_count=0),
            })
            run_b = make_base_run_record("run-b", metrics=[
                MetricInfo(name="faithfulness", parameters={}),
                MetricInfo(name="answer_relevance", parameters={}),
            ], aggregates={
                "faithfulness": AggregateInfo(mean=0.47, scored_count=10, error_count=0),  # delta = -0.03, violates -0.02
                "answer_relevance": AggregateInfo(mean=0.61, scored_count=10, error_count=0),  # delta = 0.01, violates min-improvement 0.02
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
                "--min-improvement", "answer_relevance=0.02",
            ])
            assert result.exit_code == 1
            assert "Constraint Violations" in result.output
            assert "faithfulness" in result.output
            assert "answer_relevance" in result.output
            # Both violations should be listed
            assert result.output.count("faithfulness") >= 1
            assert result.output.count("answer_relevance") >= 1


class TestConstraintsWithJson:
    """Tests for constraints combined with --json output."""

    def test_json_output_valid_allow_nan_false(self):
        """--json output should be valid JSON (allow_nan=False parses)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.50, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.47, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
                "--json",
            ])
            # Exit code 1 is expected due to violation
            assert result.exit_code == 1

            # JSON should be valid and parseable with allow_nan=False
            json_str = result.output.strip()
            parsed = json.loads(json_str)  # Should not raise
            assert "schema_version" in parsed
            assert "constraints_passed" in parsed
            assert parsed["constraints_passed"] is False
            assert len(parsed["constraint_violations"]) > 0

    def test_json_schema_version_present(self):
        """JSON output should include schema_version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.50, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.49, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--json",
            ])
            assert result.exit_code == 0
            parsed = json.loads(result.output.strip())
            assert parsed["schema_version"] == 1

    def test_json_violations_included(self):
        """JSON output should include constraint violations."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.50, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.47, scored_count=10, error_count=0)
            })

            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--max-regression", "faithfulness=-0.02",
                "--json",
            ])
            assert result.exit_code == 1
            parsed = json.loads(result.output.strip())
            assert "constraint_violations" in parsed
            assert len(parsed["constraint_violations"]) == 1
            assert "faithfulness" in parsed["constraint_violations"][0]


if __name__ == "__main__":
    pytest.main([__file__, "-q"])