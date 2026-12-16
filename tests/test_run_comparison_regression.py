"""
Regression tests for existing `rageval compare` and `rageval gate` commands.

These tests verify that the original compare and gate commands (which operate on
JSON result files, not experiment runs) have not regressed after the addition
of the `rageval runs compare` command.

This file is separate from the new run comparison tests to clearly distinguish
between the two command families.
"""

import json
import tempfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from rag_score.cli import cli
from rag_score.experiments.models import RunRecord


class TestCompareCommandRegression:
    """Tests for the existing `rageval compare` command (not `runs compare`)."""

    def _write_result_file(self, path: Path, summary: dict, scores: list | None = None) -> None:
        """Helper to write a valid result file."""
        payload = {
            "run_id": "test-run",
            "summary": summary,
            "results": [],
            "scores": scores if scores is not None else [],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_compare_basic_successful_comparison(self):
        """Basic successful comparison with metric delta calculations."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("a.json"), {"precision_at_5": 0.8, "faithfulness": 0.9})
            self._write_result_file(Path("b.json"), {"precision_at_5": 0.85, "faithfulness": 0.85})
            result = runner.invoke(cli, ["compare", "a.json", "b.json"])
            assert result.exit_code == 0
            # Check the output table structure
            assert "| Metric | main | This PR | Delta |" in result.output
            assert "|---|---|---|---|" in result.output
            # precision_at_5: 0.8 -> 0.85, delta +0.05 (>0.02) -> improvement
            assert "| precision_at_5 | 0.800 | 0.850 | +0.050 ✅ |" in result.output
            # faithfulness: 0.9 -> 0.85, delta -0.05 (<-0.02) -> regression
            assert "| faithfulness | 0.900 | 0.850 | -0.050 ⚠️ |" in result.output

    def test_compare_metric_delta_calculations(self):
        """Verify delta calculations are correct for various scenarios."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("a.json"), {"metric1": 0.5, "metric2": 0.3, "metric3": 0.0})
            self._write_result_file(Path("b.json"), {"metric1": 0.7, "metric2": 0.3, "metric3": 0.1})
            result = runner.invoke(cli, ["compare", "a.json", "b.json"])
            assert result.exit_code == 0
            # metric1: delta +0.200
            assert "| metric1 | 0.500 | 0.700 | +0.200 ✅ |" in result.output
            # metric2: delta +0.000 (no change, within threshold)
            assert "| metric2 | 0.300 | 0.300 | +0.000 |" in result.output
            # metric3: baseline 0.0 -> 0.1, delta +0.100
            assert "| metric3 | 0.000 | 0.100 | +0.100 ✅ |" in result.output

    def test_compare_table_output_format(self):
        """Verify markdown table output format matches expected structure."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("a.json"), {"m1": 0.5})
            self._write_result_file(Path("b.json"), {"m1": 0.6})
            result = runner.invoke(cli, ["compare", "a.json", "b.json"])
            assert result.exit_code == 0
            lines = result.output.strip().split("\n")
            assert len(lines) == 3  # header, separator, data row
            assert lines[0] == "| Metric | main | This PR | Delta |"
            assert lines[1] == "|---|---|---|---|"
            assert "| m1 | 0.500 | 0.600 | +0.100 ✅ |" == lines[2]

    def test_compare_json_output(self):
        """Verify JSON output is not supported by the compare command (it only outputs markdown)."""
        # The original compare command does NOT have a --json flag
        # This test ensures we don't accidentally add one
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("a.json"), {"m1": 0.5})
            self._write_result_file(Path("b.json"), {"m1": 0.6})
            result = runner.invoke(cli, ["compare", "a.json", "b.json", "--json"])
            # Should fail because --json is not a valid option for compare
            assert result.exit_code != 0

    def test_compare_output_file_option(self):
        """Verify --output writes markdown table to file."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("a.json"), {"precision_at_5": 0.8})
            self._write_result_file(Path("b.json"), {"precision_at_5": 0.9})
            result = runner.invoke(cli, ["compare", "a.json", "b.json", "--output", "comparison.md"])
            assert result.exit_code == 0
            assert "Comparison table written to comparison.md" in result.output
            assert Path("comparison.md").exists()
            content = Path("comparison.md").read_text(encoding="utf-8")
            assert "| Metric | main | This PR | Delta |" in content
            assert "| precision_at_5 | 0.800 | 0.900 | +0.100 ✅ |" in content

    def test_compare_threshold_option(self):
        """Verify --threshold option changes delta classification."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("a.json"), {"precision_at_5": 0.8})
            self._write_result_file(Path("b.json"), {"precision_at_5": 0.81})  # delta 0.01
            # Default threshold 0.02 -> no emoji
            result = runner.invoke(cli, ["compare", "a.json", "b.json", "--threshold", "0.02"])
            assert result.exit_code == 0
            assert "| precision_at_5 | 0.800 | 0.810 | +0.010 |" in result.output
            # Lower threshold -> improvement emoji
            result = runner.invoke(cli, ["compare", "a.json", "b.json", "--threshold", "0.005"])
            assert result.exit_code == 0
            assert "| precision_at_5 | 0.800 | 0.810 | +0.010 ✅ |" in result.output

    def test_compare_with_significance_flag(self):
        """Verify --with-significance adds statistical significance info."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            # Create scores for significance testing
            scores_a = [
                {"case_id": "1", "metrics": {"faithfulness": 0.8}},
                {"case_id": "2", "metrics": {"faithfulness": 0.9}},
            ]
            scores_b = [
                {"case_id": "1", "metrics": {"faithfulness": 0.7}},
                {"case_id": "2", "metrics": {"faithfulness": 0.8}},
            ]
            self._write_result_file(Path("a.json"), {"faithfulness": 0.85}, scores_a)
            self._write_result_file(Path("b.json"), {"faithfulness": 0.75}, scores_b)
            result = runner.invoke(cli, ["compare", "a.json", "b.json", "--with-significance"])
            assert result.exit_code == 0
            # Should contain significance indicators
            assert "🔬" in result.output or "📊" in result.output
            assert "p=" in result.output or "method=" in result.output

    def test_compare_invalid_inputs_exit_codes(self):
        """Verify exit codes for various invalid inputs."""
        runner = CliRunner()

        # Missing arguments
        result = runner.invoke(cli, ["compare"])
        assert result.exit_code != 0
        assert "missing" in result.output.lower() or "required" in result.output.lower()

        # Non-existent files
        with runner.isolated_filesystem():
            result = runner.invoke(cli, ["compare", "file1.json", "file2.json"])
            assert result.exit_code != 0
            assert "does not exist" in result.output.lower() or "not found" in result.output.lower()

        # Malformed JSON
        with runner.isolated_filesystem():
            Path("bad.json").write_text("{ not valid json")
            self._write_result_file(Path("good.json"), {"m1": 0.5})
            result = runner.invoke(cli, ["compare", "bad.json", "good.json"])
            assert result.exit_code != 0
            assert "Failed to read or parse JSON file" in result.output
            assert "Traceback" not in result.output

        # Missing summary field
        with runner.isolated_filesystem():
            Path("nosummary.json").write_text('{"run_id": "test", "results": [], "scores": []}')
            self._write_result_file(Path("good.json"), {"m1": 0.5})
            result = runner.invoke(cli, ["compare", "nosummary.json", "good.json"])
            assert result.exit_code != 0
            assert "missing or has invalid 'summary' field" in result.output

    def test_compare_missing_metric_handling(self):
        """Verify metrics present in only one file show N/A."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("a.json"), {"precision_at_5": 0.8})
            self._write_result_file(Path("b.json"), {"faithfulness": 0.9})
            result = runner.invoke(cli, ["compare", "a.json", "b.json"])
            assert result.exit_code == 0
            assert "| precision_at_5 | 0.800 | N/A | N/A |" in result.output
            assert "| faithfulness | N/A | 0.900 | N/A |" in result.output

    def test_compare_help_output(self):
        """Verify help text works and contains expected options."""
        runner = CliRunner()
        result = runner.invoke(cli, ["compare", "--help"])
        assert result.exit_code == 0
        assert "results" in result.output.lower()
        assert "--output" in result.output
        assert "--threshold" in result.output
        assert "--with-significance" in result.output


class TestGateCommandRegression:
    """Tests for the existing `rageval gate` command."""

    def _write_result_file(self, path: Path, summary: dict, scores: list | None = None) -> None:
        """Helper to write a valid result file with scores (required for gate)."""
        payload = {
            "run_id": "test-run",
            "summary": summary,
            "results": [],
            "scores": scores if scores is not None else [],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_gate_passing_min_score(self):
        """Gate passes when metric meets minimum score threshold."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("results.json"), {"faithfulness": 0.85})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8})
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json", "--min-score", "faithfulness=0.8"])
            assert result.exit_code == 0
            assert "PASS" in result.output

    def test_gate_failing_min_score(self):
        """Gate fails when metric is below minimum score threshold."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("results.json"), {"faithfulness": 0.75})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8})
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json", "--min-score", "faithfulness=0.8"])
            assert result.exit_code == 2
            assert "FAIL" in result.output

    def test_gate_passing_max_regression(self):
        """Gate passes when regression is within allowed threshold."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            # baseline: 0.8, current: 0.78 -> regression = 0.02, max allowed = 0.03 -> PASS
            self._write_result_file(Path("results.json"), {"faithfulness": 0.78})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8})
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json", "--max-regression", "faithfulness=0.03"])
            assert result.exit_code == 0
            assert "PASS" in result.output

    def test_gate_failing_max_regression(self):
        """Gate fails when regression exceeds allowed threshold."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            # baseline: 0.8, current: 0.75 -> regression = 0.05, max allowed = 0.03 -> FAIL
            self._write_result_file(Path("results.json"), {"faithfulness": 0.75})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8})
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json", "--max-regression", "faithfulness=0.03"])
            assert result.exit_code == 2
            assert "FAIL" in result.output

    def test_gate_threshold_boundary_inclusive(self):
        """Boundary values are inclusive (regression == max_regression passes)."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            # Use values that avoid floating point precision issues
            # baseline: 0.5, current: 0.3 -> regression = 0.2, max allowed = 0.2 -> PASS (inclusive)
            self._write_result_file(Path("results.json"), {"faithfulness": 0.3})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.5})
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json", "--max-regression", "faithfulness=0.2"])
            assert result.exit_code == 0
            assert "PASS" in result.output

    def test_gate_multiple_metrics(self):
        """Gate evaluates multiple metrics correctly."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("results.json"), {"faithfulness": 0.85, "precision": 0.9})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8, "precision": 0.85})
            result = runner.invoke(
                cli,
                [
                    "gate", "results.json", "baseline.json",
                    "--min-score", "faithfulness=0.8",
                    "--max-regression", "precision=0.02",
                ],
            )
            assert result.exit_code == 0
            assert "faithfulness" in result.output
            assert "precision" in result.output
            assert "PASS" in result.output

    def test_gate_missing_inputs_fails(self):
        """Missing metric in results or baseline fails the gate."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            # Metric in results but not in baseline -> max_regression fails
            self._write_result_file(Path("results.json"), {"faithfulness": 0.85})
            self._write_result_file(Path("baseline.json"), {"precision": 0.8})
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json", "--max-regression", "faithfulness=0.05"])
            assert result.exit_code == 2
            assert "FAIL" in result.output

    def test_gate_max_regression_significant_with_scores(self):
        """Gate uses significance test for max-regression-significant rules."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            # Create scores with clear difference
            scores_baseline = [
                {"case_id": str(i), "metrics": {"faithfulness": 0.8 + (i % 2) * 0.05}}
                for i in range(20)
            ]
            scores_results = [
                {"case_id": str(i), "metrics": {"faithfulness": 0.7 + (i % 2) * 0.05}}
                for i in range(20)
            ]
            self._write_result_file(Path("results.json"), {"faithfulness": 0.75}, scores_results)
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.82}, scores_baseline)
            result = runner.invoke(
                cli,
                [
                    "gate", "results.json", "baseline.json",
                    "--max-regression-significant", "faithfulness=0.05",
                    "--significance-level", "0.05",
                ],
            )
            # Should run without error and produce output
            assert result.exit_code in (0, 2)
            assert "max_regression_significant" in result.output or "faithfulness" in result.output

    def test_gate_config_file(self):
        """Gate reads configuration from JSON file."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("results.json"), {"faithfulness": 0.85})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8})
            config = {"min_score": {"faithfulness": 0.8}}
            Path("gate_config.json").write_text(json.dumps(config))
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json", "--gate-config", "gate_config.json"])
            assert result.exit_code == 0
            assert "PASS" in result.output

    def test_gate_inline_overrides_config(self):
        """Inline flags override config file values."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("results.json"), {"faithfulness": 0.75})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8})
            # Config says min 0.8 (would fail), inline says min 0.7 (should pass)
            config = {"min_score": {"faithfulness": 0.8}}
            Path("gate_config.json").write_text(json.dumps(config))
            result = runner.invoke(
                cli,
                [
                    "gate", "results.json", "baseline.json",
                    "--gate-config", "gate_config.json",
                    "--min-score", "faithfulness=0.7",
                ],
            )
            assert result.exit_code == 0
            assert "PASS" in result.output

    def test_gate_output_file(self):
        """Gate writes markdown table to output file."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("results.json"), {"faithfulness": 0.85})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8})
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json", "--min-score", "faithfulness=0.8", "--output", "gate.md"])
            assert result.exit_code == 0
            assert "Gate evaluation table written to gate.md" in result.output
            assert Path("gate.md").exists()
            content = Path("gate.md").read_text(encoding="utf-8")
            assert "PASS" in content

    def test_gate_no_rules_configured(self):
        """Gate exits 0 with message when no rules configured."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            self._write_result_file(Path("results.json"), {"faithfulness": 0.85})
            self._write_result_file(Path("baseline.json"), {"faithfulness": 0.8})
            result = runner.invoke(cli, ["gate", "results.json", "baseline.json"])
            assert result.exit_code == 0
            assert "No quality gates configured" in result.output

    def test_gate_invalid_inputs_exit_codes(self):
        """Verify exit codes for various invalid inputs."""
        runner = CliRunner()

        # Missing arguments
        result = runner.invoke(cli, ["gate"])
        assert result.exit_code != 0
        assert "missing" in result.output.lower() or "required" in result.output.lower()

        # Non-existent files
        with runner.isolated_filesystem():
            result = runner.invoke(cli, ["gate", "file1.json", "file2.json"])
            assert result.exit_code != 0
            assert "does not exist" in result.output.lower() or "not found" in result.output.lower()

        # Malformed JSON
        with runner.isolated_filesystem():
            Path("bad.json").write_text("{ not valid json")
            self._write_result_file(Path("good.json"), {"m1": 0.5})
            result = runner.invoke(cli, ["gate", "bad.json", "good.json"])
            assert result.exit_code != 0
            assert "Failed to read or parse JSON file" in result.output

        # Missing summary field
        with runner.isolated_filesystem():
            Path("nosummary.json").write_text('{"run_id": "test", "results": [], "scores": []}')
            self._write_result_file(Path("good.json"), {"m1": 0.5})
            result = runner.invoke(cli, ["gate", "nosummary.json", "good.json"])
            assert result.exit_code != 0
            assert "missing or has invalid 'summary' field" in result.output

        # Missing scores field (required for gate)
        with runner.isolated_filesystem():
            Path("noscores.json").write_text('{"run_id": "test", "summary": {"m1": 0.5}, "results": []}')
            self._write_result_file(Path("good.json"), {"m1": 0.5}, [])
            result = runner.invoke(cli, ["gate", "noscores.json", "good.json"])
            assert result.exit_code != 0
            assert "missing or has invalid 'scores' field" in result.output

    def test_gate_help_output(self):
        """Verify help text works and contains expected options."""
        runner = CliRunner()
        result = runner.invoke(cli, ["gate", "--help"])
        assert result.exit_code == 0
        assert "baseline" in result.output.lower()
        assert "gate" in result.output.lower()
        assert "--min-score" in result.output
        assert "--max-regression" in result.output
        assert "--max-regression-significant" in result.output
        assert "--gate-config" in result.output
        assert "--output" in result.output


class TestCommandIsolation:
    """Verify all three command families are registered and don't conflict."""

    def test_compare_command_registered(self):
        """The original `rageval compare` command is registered."""
        runner = CliRunner()
        result = runner.invoke(cli, ["compare", "--help"])
        assert result.exit_code == 0
        assert "results" in result.output.lower()

    def test_gate_command_registered(self):
        """The original `rageval gate` command is registered."""
        runner = CliRunner()
        result = runner.invoke(cli, ["gate", "--help"])
        assert result.exit_code == 0
        assert "baseline" in result.output.lower()

    def test_runs_compare_command_registered(self):
        """The new `rageval runs compare` command is registered."""
        runner = CliRunner()
        result = runner.invoke(cli, ["runs", "compare", "--help"])
        assert result.exit_code == 0
        assert "compare" in result.output.lower()

    def test_no_command_conflicts(self):
        """Commands don't have conflicting names or arguments."""
        runner = CliRunner()
        # Main help shows all three
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "compare" in result.output
        assert "gate" in result.output
        assert "runs" in result.output

    def test_compare_vs_runs_compare_different_args(self):
        """`compare` takes two result files, `runs compare` takes run IDs + --dir."""
        runner = CliRunner()
        # compare: two positional file args
        result = runner.invoke(cli, ["compare", "--help"])
        assert result.exit_code == 0
        assert "RESULTS_A" in result.output or "results_a" in result.output.lower()

        # runs compare: two positional run IDs, --dir option
        result = runner.invoke(cli, ["runs", "compare", "--help"])
        assert result.exit_code == 0
        assert "RUN_A" in result.output or "run_a" in result.output.lower()
        assert "--dir" in result.output


class TestMissingPerCaseScoresLegacyFallback:
    """Verify the legacy fallback test behavior."""

    def test_missing_per_case_scores_legacy_fallback_exit_code_0(self):
        """
        Confirms test_missing_per_case_scores_legacy_fallback asserts exit code 0.
        This test mirrors the one in test_run_comparison_edge_cases.py to ensure
        the behavior is documented and verified here as well.
        """
        from datetime import datetime, timezone

        from click.testing import CliRunner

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
                created_at=datetime.now(timezone.utc),
                status="completed",
                duration_seconds=1.0,
                environment=EnvironmentInfo(
                    python_version="3.11",
                    platform="test",
                    rag_score_version=rag_score_version,
                    git_commit=None,
                ),
                dataset=DatasetInfo(name="test-dataset", version="1.0", content_hash=dataset_hash, case_count=case_count, path="test-dataset.json"),
                config_snapshot={},
                metrics=metrics,
                judge_info=judge_info,
                seed=42,
                aggregates=aggregates,
                performance=PerformanceInfo(),
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            run_a = make_base_run_record("run-a", aggregates={
                "faithfulness": AggregateInfo(mean=0.5, scored_count=10, error_count=0)
            })
            run_b = make_base_run_record("run-b", aggregates={
                "faithfulness": AggregateInfo(mean=0.6, scored_count=10, error_count=0)
            })

            # Save WITHOUT per_case_scores
            store.save(run_a)
            store.save(run_b)

            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
            ])

            assert result.exit_code == 0
            assert "Per-case scores not available" in result.output


class TestCorruptFileJSONIntegration:
    """Verify corrupt-file JSON error response for `runs compare --json`."""

    def _make_base_run_record(self, run_id: str, aggregates: dict) -> "RunRecord":
        """Helper to create a minimal RunRecord."""
        from datetime import datetime, timezone

        from rag_score.experiments.models import (
            DatasetInfo,
            EnvironmentInfo,
            JudgeInfo,
            MetricInfo,
            PerformanceInfo,
            RunRecord,
        )
        return RunRecord(
            run_id=run_id,
            project_name="test-project",
            created_at=datetime.now(timezone.utc),
            status="completed",
            duration_seconds=1.0,
            environment=EnvironmentInfo(
                python_version="3.11",
                platform="test",
                rag_score_version="1.0.0",
                git_commit=None,
            ),
            dataset=DatasetInfo(name="test-dataset", version="1.0", content_hash="abc123def456", case_count=10, path="test-dataset.json"),
            config_snapshot={},
            metrics=[MetricInfo(name="faithfulness", parameters={"threshold": 0.5})],
            judge_info=JudgeInfo(provider="openai", model="gpt-4o-mini"),
            seed=42,
            aggregates=aggregates,
            performance=PerformanceInfo(),
        )

    def _setup_corrupt_test(self, tmpdir: str, corrupt_content: str) -> tuple:
        """Setup store and runs with corrupt per_case_scores.json."""
        from rag_score.experiments.models import AggregateInfo
        from rag_score.experiments.storage import ExperimentStore
        store = ExperimentStore(base_path=tmpdir)
        run_a = self._make_base_run_record("run-a", aggregates={
            "faithfulness": AggregateInfo(mean=0.5, scored_count=10, error_count=0)
        })
        run_b = self._make_base_run_record("run-b", aggregates={
            "faithfulness": AggregateInfo(mean=0.6, scored_count=10, error_count=0)
        })
        store.save(run_a)
        store.save(run_b)
        run_dir = store._run_dir("run-a")
        (run_dir / "per_case_scores.json").write_text(corrupt_content)
        return store, run_a, run_b

    def test_malformed_json_in_json_mode(self):
        """Malformed JSON -> exit 2, stdout is valid JSON error object."""
        import json
        import tempfile

        from click.testing import CliRunner

        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_corrupt_test(tmpdir, "not valid json")
            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--json",
            ])
            assert result.exit_code == 2
            parsed = json.loads(result.output.strip(), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NaN/Infinity not allowed")))
            assert parsed["schema_version"] == 1
            assert parsed["error"] == "comparison_error"
            assert "Malformed per_case_scores.json" in parsed["message"]
            assert "run-a" in parsed["message"]

    def test_invalid_top_level_structure_in_json_mode(self):
        """Invalid top-level structure (array not dict) -> exit 2, stdout is valid JSON error object."""
        import json
        import tempfile

        from click.testing import CliRunner

        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_corrupt_test(tmpdir, '["not", "a", "dict"]')
            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--json",
            ])
            assert result.exit_code == 2
            parsed = json.loads(result.output.strip(), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NaN/Infinity not allowed")))
            assert parsed["schema_version"] == 1
            assert parsed["error"] == "comparison_error"
            assert "expected dict" in parsed["message"].lower()

    def test_invalid_nested_structure_in_json_mode(self):
        """Invalid nested structure (non-dict case value) -> exit 2, stdout is valid JSON error object."""
        import json
        import tempfile

        from click.testing import CliRunner

        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_corrupt_test(tmpdir, '{"case_1": "not a dict"}')
            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--json",
            ])
            assert result.exit_code == 2
            parsed = json.loads(result.output.strip(), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NaN/Infinity not allowed")))
            assert parsed["schema_version"] == 1
            assert parsed["error"] == "comparison_error"
            assert "non-dict value" in parsed["message"].lower()

    def test_non_numeric_score_in_json_mode(self):
        """Non-numeric score value -> exit 2, stdout is valid JSON error object."""
        import json
        import tempfile

        from click.testing import CliRunner

        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_corrupt_test(tmpdir, '{"case_1": {"faithfulness": "not a number"}}')
            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
                "--json",
            ])
            assert result.exit_code == 2
            parsed = json.loads(result.output.strip(), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NaN/Infinity not allowed")))
            assert parsed["schema_version"] == 1
            assert parsed["error"] == "comparison_error"
            assert "expected number" in parsed["message"].lower()

    def test_corrupt_file_table_mode_unchanged(self):
        """Table mode retains readable diagnostic (no JSON)."""
        import tempfile

        from click.testing import CliRunner

        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_corrupt_test(tmpdir, "not valid json")
            runner = CliRunner()
            result = runner.invoke(cli, [
                "runs", "compare", "run-a", "run-b",
                "--dir", tmpdir,
            ])
            assert result.exit_code == 2
            assert "Malformed per_case_scores.json" in result.output
            assert "run-a" in result.output
            assert "Traceback" not in result.output


if __name__ == "__main__":
    pytest.main([__file__, "-q"])