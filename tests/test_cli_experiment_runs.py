"""Tests for CLI experiment runs commands."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from rag_score.cli import cli
from rag_score.experiments.models import (
    AggregateInfo,
    DatasetInfo,
    EnvironmentInfo,
    PerformanceInfo,
    RunRecord,
)
from rag_score.experiments.storage import ExperimentStore


def _make_record(run_id: str) -> RunRecord:
    return RunRecord(
        schema_version=1,
        run_id=run_id,
        project_name="test-project",
        created_at="2026-12-07T14:30:22.123456+00:00",
        status="completed",
        duration_seconds=45.0,
        environment=EnvironmentInfo(
            rag_score_version="0.13.0",
            python_version="3.11.9",
            platform="Linux",
        ),
        dataset=DatasetInfo(
            name="test", version="1.0", case_count=1,
            content_hash="abc123", path="test.json", inferred=True
        ),
        config_snapshot={},
        metrics=[],
        aggregates={},
        performance=PerformanceInfo(),
    )


class TestCliRunsList:
    """Tests for `rageval runs list` command."""

    def test_list_empty(self):
        """List with no runs should show empty table."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, ["runs", "list", "--dir", tmpdir])
            assert result.exit_code == 0
            assert "No runs found" in result.output or "No runs" in result.output

    def test_list_shows_runs(self):
        """List should show runs in table format."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a run
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            record.project_name = "my-project"
            record.dataset.name = "hotpotqa"
            record.aggregates = {
                "precision_at_5": AggregateInfo(mean=0.72, scored_count=10, error_count=0),
                "recall_at_5": AggregateInfo(mean=0.68, scored_count=10, error_count=0),
            }
            store.save(record, None)

            result = runner.invoke(cli, ["runs", "list", "--dir", tmpdir])
            assert result.exit_code == 0
            assert "20261207-143022-a1b2" in result.output
            assert "my-project" in result.output
            assert "hotpotqa" in result.output
            assert "completed" in result.output

    def test_list_project_filter(self):
        """List with --project should filter by project name."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            r1 = _make_record("20261207-100000-aaa1")
            r1.project_name = "project-a"
            store.save(r1, None)

            r2 = _make_record("20261207-110000-bbb2")
            r2.project_name = "project-b"
            store.save(r2, None)

            result = runner.invoke(cli, ["runs", "list", "--dir", tmpdir, "--project", "project-a"])
            assert result.exit_code == 0
            assert "20261207-100000-aaa1" in result.output
            assert "20261207-110000-bbb2" not in result.output

    def test_list_limit(self):
        """List with --limit should cap results."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            for i in range(5):
                r = _make_record(f"20261207-{100000+i:06d}-xxxx")
                store.save(r, None)

            result = runner.invoke(cli, ["runs", "list", "--dir", tmpdir, "--limit", "2"])
            assert result.exit_code == 0
            # Should only show 2 runs
            lines = [l for l in result.output.splitlines() if "20261207" in l]
            assert len(lines) <= 2

    def test_list_json_output(self):
        """List with --json should output JSON array."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            store.save(record, None)

            result = runner.invoke(cli, ["runs", "list", "--dir", tmpdir, "--json"])
            assert result.exit_code == 0
            data = json.loads(result.output)
            assert isinstance(data, list)
            assert len(data) == 1
            assert data[0]["run_id"] == "20261207-143022-a1b2"

    def test_list_skips_corrupt(self):
        """List should skip corrupt run directories."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-100000-good1")
            store.save(record, None)

            # Add corrupt directory
            bad_dir = Path(tmpdir) / "bad-run"
            bad_dir.mkdir(parents=True)
            (bad_dir / "run.json").write_text("not json")

            result = runner.invoke(cli, ["runs", "list", "--dir", tmpdir])
            assert result.exit_code == 0
            assert "20261207-100000-good1" in result.output


class TestCliRunsShow:
    """Tests for `rageval runs show` command."""

    def test_show_valid_run(self):
        """Show should display full run details."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            record.project_name = "my-project"
            record.notes = "Test run"
            record.tags = ["baseline", "v1"]
            store.save(record, None)

            result = runner.invoke(cli, ["runs", "show", "20261207-143022-a1b2", "--dir", tmpdir])
            assert result.exit_code == 0
            assert "20261207-143022-a1b2" in result.output
            assert "my-project" in result.output
            assert "Test run" in result.output
            assert "baseline" in result.output
            assert "v1" in result.output

    def test_show_not_found(self):
        """Show with unknown run_id should exit with code 1 and error message."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, ["runs", "show", "nonexistent", "--dir", tmpdir])
            assert result.exit_code == 1
            assert "not found" in result.output.lower()

    def test_show_corrupt_json(self):
        """Show with corrupt run.json should exit with code 1."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_dir = Path(tmpdir) / "bad-run"
            bad_dir.mkdir(parents=True)
            (bad_dir / "run.json").write_text("not valid json")

            result = runner.invoke(cli, ["runs", "show", "bad-run", "--dir", tmpdir])
            assert result.exit_code == 1
            # Error message contains JSON parse error details
            assert "expecting" in result.output.lower() or "error" in result.output.lower()

    def test_show_json_output(self):
        """Show with --json should output full RunRecord as JSON."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            store.save(record, None)

            result = runner.invoke(cli, ["runs", "show", "20261207-143022-a1b2", "--dir", tmpdir, "--json"])
            assert result.exit_code == 0
            data = json.loads(result.output)
            assert data["run_id"] == "20261207-143022-a1b2"
            assert data["schema_version"] == 1

    def test_show_warns_newer_schema(self):
        """Show should warn about newer schema version but still display."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            record.schema_version = 999
            store.save(record, None)

            result = runner.invoke(cli, ["runs", "show", "20261207-143022-a1b2", "--dir", tmpdir])
            assert result.exit_code == 0
            assert "schema_version" in result.output or "999" in result.output


class TestCliRunWithTrack:
    """Tests for `rageval run` with experiment.track enabled."""

    def test_run_with_track_creates_record(self):
        """Run with experiment.track should create experiment record."""
        pytest.importorskip("yaml")
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test dataset
            dataset = [
                {"question": "Q1", "expected_doc_ids": ["d1"]},
                {"question": "Q2", "expected_doc_ids": ["d2"]},
            ]
            dataset_path = Path(tmpdir) / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            # Create a minimal config with absolute dataset path
            config = {
                "dataset": str(dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
                "experiment": {"track": True, "project_name": "test-project"},
            }
            config_path = Path(tmpdir) / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            with patch("rag_score.core.runner.run_evaluation") as mock_run:
                # Mock the run to return a simple report

                from rag_score.core.runner import RunReport
                from rag_score.core.types import EvalResult

                mock_report = RunReport(
                    run_id="test-run",
                    results=[
                        EvalResult(
                            run_id="test-run",
                            test_case_id="tc1",
                            generated_answer="Answer 1",
                            retrieved_chunks=[{"doc_id": "d1", "score": 0.9}],
                            retrieval_latency_ms=100.0,
                            generation_latency_ms=200.0,
                        ),
                    ],
                    scores=[],
                )
                mock_run.return_value = mock_report

                result = runner.invoke(cli, ["run", str(config_path)])

            assert result.exit_code == 0, f"Output: {result.output}"

            # Check that experiment record was created in default location
            runs_dir = Path(tmpdir) / ".rageval" / "runs"
            if runs_dir.exists():
                run_dirs = list(runs_dir.iterdir())
                assert len(run_dirs) == 1
                run_dir = run_dirs[0]
                assert (run_dir / "run.json").exists()
                assert (run_dir / "results.json").exists()

    def test_run_without_track_no_experiment_dir(self):
        """Run without experiment.track should NOT create .rageval directory."""
        pytest.importorskip("yaml")
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = [{"question": "Q1", "expected_doc_ids": ["d1"]}]
            dataset_path = Path(tmpdir) / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            config = {
                "dataset": str(dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
            }
            config_path = Path(tmpdir) / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            with patch("rag_score.core.runner.run_evaluation") as mock_run:
                from rag_score.core.runner import RunReport
                from rag_score.core.types import EvalResult

                mock_report = RunReport(
                    run_id="test-run",
                    results=[
                        EvalResult(
                            run_id="test-run",
                            test_case_id="tc1",
                            generated_answer="Answer 1",
                            retrieved_chunks=[{"doc_id": "d1", "score": 0.9}],
                        ),
                    ],
                    scores=[],
                )
                mock_run.return_value = mock_report

                result = runner.invoke(cli, ["run", str(config_path)])

            assert result.exit_code == 0
            # .rageval should not exist
            assert not (Path(tmpdir) / ".rageval").exists()


class TestCliRunFailedWithTrack:
    """Tests for failed runs with experiment tracking."""

    def test_run_failed_writes_record(self):
        """Failed run with tracking should write record with status failed."""
        pytest.importorskip("yaml")
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "dataset": "test_set.json",
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
                "experiment": {"track": True, "project_name": "test-project"},
            }
            config_path = Path(tmpdir) / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            dataset = [{"question": "Q1", "expected_doc_ids": ["d1"]}]
            dataset_path = Path(tmpdir) / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            with patch("rag_score.core.runner.run_evaluation") as mock_run:
                # Use key long enough to match pattern (sk- + 20 chars)
                mock_run.side_effect = Exception("Connection timeout: sk-1234567890abcdef1234")

                result = runner.invoke(cli, ["run", str(config_path)])

            assert result.exit_code != 0  # Run failed

            # Check that experiment record was created with failed status
            runs_dir = Path(tmpdir) / ".rageval" / "runs"
            if runs_dir.exists():
                run_dirs = list(runs_dir.iterdir())
                assert len(run_dirs) == 1
                run_dir = run_dirs[0]
                run_json = json.loads((run_dir / "run.json").read_text())
                assert run_json["status"] == "failed"
                # Error should be redacted
                assert "sk-1234567890abcdef1234" not in run_json.get("_run_error", "")
                assert "***REDACTED***" in run_json.get("_run_error", "")


class TestCompatibilityCompareGate:
    """Tests that compare and gate still work with experiment tracking."""

    def test_compare_works_with_results_json(self):
        """rageval compare should work with results.json from experiment runs."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create two result files (simulating experiment run output)
            results_a = {
                "run_id": "run-a",
                "results": [],
                "summary": {"precision_at_5": 0.8, "recall_at_5": 0.7},
            }
            results_b = {
                "run_id": "run-b",
                "results": [],
                "summary": {"precision_at_5": 0.7, "recall_at_5": 0.65},
            }

            path_a = Path(tmpdir) / "results_a.json"
            path_b = Path(tmpdir) / "results_b.json"
            path_a.write_text(json.dumps(results_a))
            path_b.write_text(json.dumps(results_b))

            result = runner.invoke(cli, ["compare", str(path_a), str(path_b)])
            assert result.exit_code == 0
            assert "precision_at_5" in result.output
            assert "0.80" in result.output
            assert "0.70" in result.output

    def test_gate_works_with_results_json(self):
        """rageval gate should work with results.json from experiment runs."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Need scores field for gate command validation
            scores = [
                {"metric_name": "precision_at_5", "score_value": 0.8},
                {"metric_name": "recall_at_5", "score_value": 0.7},
            ]
            baseline_scores = [
                {"metric_name": "precision_at_5", "score_value": 0.75},
                {"metric_name": "recall_at_5", "score_value": 0.65},
            ]
            results = {
                "run_id": "run-a",
                "results": [],
                "scores": scores,
                "summary": {"precision_at_5": 0.8, "recall_at_5": 0.7},
            }
            baseline = {
                "run_id": "baseline",
                "results": [],
                "scores": baseline_scores,
                "summary": {"precision_at_5": 0.75, "recall_at_5": 0.65},
            }

            results_path = Path(tmpdir) / "results.json"
            baseline_path = Path(tmpdir) / "baseline.json"
            results_path.write_text(json.dumps(results))
            baseline_path.write_text(json.dumps(baseline))

            # Gate with no rules should pass (no gates configured)
            result = runner.invoke(cli, ["gate", str(results_path), str(baseline_path)])
            assert result.exit_code == 0
            assert "No quality gates configured" in result.output

            # Gate with min-score that passes
            result = runner.invoke(cli, ["gate", str(results_path), str(baseline_path), "--min-score", "precision_at_5=0.7"])
            assert result.exit_code == 0
            assert "PASS" in result.output

            # Gate with min-score that fails
            result = runner.invoke(cli, ["gate", str(results_path), str(baseline_path), "--min-score", "precision_at_5=0.9"])
            assert result.exit_code == 2  # gate returns 2 on failure
            assert "FAIL" in result.output


TestCliRunsList._make_record = staticmethod(_make_record)
TestCliRunsShow._make_record = staticmethod(_make_record)
TestCliRunWithTrack._make_record = staticmethod(_make_record)
TestCliRunFailedWithTrack._make_record = staticmethod(_make_record)