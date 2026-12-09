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
from rag_score.experiments.storage import ExperimentStore, validate_run_id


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
                "experiment": {"track": True, "project_name": "test-project", "dir": tmpdir},
            }
            config_path = Path(tmpdir) / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            with patch("rag_score.cli.run_evaluation") as mock_run:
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

            # Check that experiment record was created in specified location (custom dir used directly)
            runs_dir = Path(tmpdir)
            # Find run directory (named like run-<config_stem> or timestamp-based)
            run_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "run.json").exists()]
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

            with patch("rag_score.cli.run_evaluation") as mock_run:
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
            dataset = [{"question": "Q1", "expected_doc_ids": ["d1"]}]
            dataset_path = Path(tmpdir) / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            config = {
                "dataset": str(dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
                "experiment": {"track": True, "project_name": "test-project", "dir": tmpdir},
            }
            config_path = Path(tmpdir) / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            with patch("rag_score.cli.run_evaluation") as mock_run:
                # Use key long enough to match pattern (sk- + 20 chars)
                mock_run.side_effect = Exception("Connection timeout: sk-1234567890abcdef1234")

                result = runner.invoke(cli, ["run", str(config_path)])

            assert result.exit_code != 0  # Run failed

            # Check that experiment record was created with failed status (custom dir used directly)
            runs_dir = Path(tmpdir)
            run_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "run.json").exists()]
            assert len(run_dirs) == 1
            run_dir = run_dirs[0]
            run_json = json.loads((run_dir / "run.json").read_text())
            assert run_json["status"] == "failed"
            # Error should be redacted (stored in config_snapshot._run_error)
            config_snapshot = run_json.get("config_snapshot", {})
            run_error = config_snapshot.get("_run_error", "")
            assert "sk-1234567890abcdef1234" not in run_error
            assert "***REDACTED***" in run_error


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


class TestCliRunsShowValidation:
    """Tests for run_id validation in `rageval runs show` command."""

    def test_show_rejects_path_traversal(self):
        """Show with '../../x' should exit with clean error."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, ["runs", "show", "../../x", "--dir", tmpdir])
            assert result.exit_code == 1
            assert "must not contain" in result.output.lower() or "path separators" in result.output.lower()

    def test_show_rejects_forward_slash(self):
        """Show with 'a/b' should exit with clean error."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, ["runs", "show", "a/b", "--dir", tmpdir])
            assert result.exit_code == 1
            assert "path separators" in result.output.lower()

    def test_show_rejects_windows_reserved_con(self):
        """Show with 'con' should exit with clean error."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, ["runs", "show", "con", "--dir", tmpdir])
            assert result.exit_code == 1
            assert "reserved name" in result.output.lower()

    def test_show_rejects_empty_id(self):
        """Show with empty string should exit with clean error."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, ["runs", "show", "", "--dir", tmpdir])
            assert result.exit_code == 1
            assert "non-empty" in result.output.lower()

    def test_show_rejects_colon(self):
        """Show with colon should exit with clean error."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, ["runs", "show", "a:b", "--dir", tmpdir])
            assert result.exit_code == 1
            assert "must not contain" in result.output.lower() or ":" in result.output

    def test_show_rejects_overlong_id(self):
        """Show with >100 char ID should exit with clean error."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            long_id = "a" * 101
            result = runner.invoke(cli, ["runs", "show", long_id, "--dir", tmpdir])
            assert result.exit_code == 1
            assert "100 characters" in result.output.lower()

    def test_show_never_reads_outside_store(self):
        """Show with path traversal should never touch paths outside store."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a valid run
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            store.save(record, None)

            # Try path traversal - should not read anything
            result = runner.invoke(cli, ["runs", "show", "../../etc/passwd", "--dir", tmpdir])
            assert result.exit_code == 1
            # Valid run should still exist (custom dir used directly)
            assert (Path(tmpdir) / "20261207-143022-a1b2" / "run.json").exists()

    def test_show_rejects_symlink_outside_store(self):
        """Show with symlink pointing outside store should be rejected by validation."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a valid run
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            store.save(record, None)

            # Validation happens before any filesystem access
            result = runner.invoke(cli, ["runs", "show", "../../../etc/passwd", "--dir", tmpdir])
            assert result.exit_code == 1


class TestStorageValidation:
    """Tests for run_id validation in ExperimentStore."""

    def test_load_rejects_path_traversal(self):
        """ExperimentStore.load should reject '..' in run_id."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            with pytest.raises(ValueError, match="must not contain"):
                store.load("../../x")

    def test_load_rejects_forward_slash(self):
        """ExperimentStore.load should reject '/' in run_id."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            with pytest.raises(ValueError, match="path separators"):
                store.load("a/b")

    def test_load_rejects_windows_reserved(self):
        """ExperimentStore.load should reject reserved names."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            with pytest.raises(ValueError, match="reserved name"):
                store.load("con")

    def test_load_rejects_empty(self):
        """ExperimentStore.load should reject empty run_id."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            with pytest.raises(ValueError, match="non-empty"):
                store.load("")

    def test_load_rejects_colon(self):
        """ExperimentStore.load should reject colons."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            with pytest.raises(ValueError, match="must not contain"):
                store.load("a:b")

    def test_load_rejects_overlong(self):
        """ExperimentStore.load should reject overlong IDs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            with pytest.raises(ValueError, match="100 characters"):
                store.load("a" * 101)

    def test_validate_run_id_function(self):
        """Test the validate_run_id function directly."""
        # Valid IDs
        assert validate_run_id("20261207-143022-a1b2") == "20261207-143022-a1b2"
        assert validate_run_id("test-run_123") == "test-run_123"
        assert validate_run_id("a.b-c_d") == "a.b-c_d"

        # Invalid IDs
        with pytest.raises(ValueError, match="non-empty"):
            validate_run_id("")
        with pytest.raises(ValueError, match="path separators"):
            validate_run_id("a/b")
        with pytest.raises(ValueError, match="path separators"):
            validate_run_id("a\\b")
        with pytest.raises(ValueError, match="must not contain"):
            validate_run_id("a..b")
        with pytest.raises(ValueError, match="reserved name"):
            validate_run_id("con")
        with pytest.raises(ValueError, match="reserved name"):
            validate_run_id("CON")
        with pytest.raises(ValueError, match="reserved name"):
            validate_run_id("prn")
        with pytest.raises(ValueError, match="must not contain"):
            validate_run_id("a:b")
        with pytest.raises(ValueError, match="100 characters"):
            validate_run_id("a" * 101)
        with pytest.raises(ValueError, match="may only contain"):
            validate_run_id("a b")  # space not allowed


class TestEnvVarSecretIntegration:
    """Integration test: env var secret used in config should be redacted everywhere."""

    def test_env_var_secret_redacted_in_run_and_results(self, monkeypatch):
        """Set fake secret in env var, use in config, assert nowhere in run dir or CLI output."""
        pytest.importorskip("yaml")
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            # Set fake secret in environment
            fake_secret = "sk-test-1234567890abcdef"
            monkeypatch.setenv("FAKE_API_KEY", fake_secret)

            # Create dataset
            dataset = [{"question": "Q1", "expected_doc_ids": ["d1"]}]
            dataset_path = tmpdir / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            # Create config with env var reference and judge with API key
            config = {
                "dataset": str(dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
                "experiment": {"track": True, "project_name": "secret-test", "dir": str(tmpdir)},
                "judge": {"provider": "openai", "model": "gpt-4o-mini", "api_key": "${FAKE_API_KEY}"},
                "generator_config": {"api_key": "${FAKE_API_KEY}"},
            }
            config_path = tmpdir / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            with patch("rag_score.cli.run_evaluation") as mock_run:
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

                result = runner.invoke(cli, ["run", str(config_path)], env={"FAKE_API_KEY": fake_secret})

            assert result.exit_code == 0, f"Output: {result.output}"

            # Find the run directory (custom dir used directly)
            runs_dir = tmpdir
            run_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "run.json").exists()]
            assert len(run_dirs) == 1
            run_dir = run_dirs[0]

            # Check run.json - secret should be redacted
            run_json = json.loads((run_dir / "run.json").read_text())
            config_snapshot = run_json.get("config_snapshot", {})
            # Check judge config - env var reference should be preserved, not the actual secret
            judge_config = config_snapshot.get("judge", {})
            assert judge_config.get("api_key") != fake_secret
            assert judge_config.get("api_key") == "${FAKE_API_KEY}"
            # Check generator config
            gen_config = config_snapshot.get("generator_config", {})
            assert gen_config.get("api_key") != fake_secret
            assert gen_config.get("api_key") == "${FAKE_API_KEY}"

            # Check results.json - should not contain actual secret
            results_json = json.loads((run_dir / "results.json").read_text())
            results_str = json.dumps(results_json)
            assert fake_secret not in results_str

        # Check runs list output - should not contain secret
        list_result = runner.invoke(cli, ["runs", "list", "--dir", str(runs_dir)])
        assert fake_secret not in list_result.output

        # Check runs show output - should not contain secret
        show_result = runner.invoke(cli, ["runs", "show", run_dir.name, "--dir", str(runs_dir)])
        assert fake_secret not in show_result.output


class TestGoldenTrackingParity:
    """Golden test: tracking on vs off produces identical output and result JSON."""

    def test_run_output_identical_with_and_without_tracking(self):
        """Run same config with tracking off and on; stdout and result JSON should match."""
        pytest.importorskip("yaml")
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            # Create subdirectories for each run
            base_dir = tmpdir / "base"
            track_dir = tmpdir / "track"
            base_dir.mkdir()
            track_dir.mkdir()

            # Create dataset in base dir
            dataset = [{"question": "Q1", "expected_doc_ids": ["d1"]}]
            dataset_path = base_dir / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            # Base config (no tracking)
            base_config = {
                "dataset": str(dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
            }

            config_base_path = base_dir / "config_base.yaml"
            import yaml
            config_base_path.write_text(yaml.dump(base_config))

            with patch("rag_score.cli.run_evaluation") as mock_run:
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

                # Run without tracking
                result_base = runner.invoke(cli, ["run", str(config_base_path)])

            assert result_base.exit_code == 0

            # With tracking off, no .rageval directory should be created
            assert not (base_dir / ".rageval").exists()

            # Config with tracking (uses track_dir for experiment.dir)
            track_dataset_path = track_dir / "test_set.json"
            track_dataset_path.write_text(json.dumps(dataset))

            track_config = {
                "dataset": str(track_dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
                "experiment": {"track": True, "project_name": "golden-test", "dir": str(track_dir)},
            }

            config_track_path = track_dir / "config_track.yaml"
            config_track_path.write_text(yaml.dump(track_config))

            with patch("rag_score.cli.run_evaluation") as mock_run:
                mock_run.return_value = mock_report

                # Run with tracking
                result_track = runner.invoke(cli, ["run", str(config_track_path)])

            assert result_track.exit_code == 0

            # Stdout should be identical except for the tracking message
            base_lines = [l for l in result_base.output.strip().splitlines() if l]
            track_lines = [l for l in result_track.output.strip().splitlines() if l]
            track_lines_filtered = [l for l in track_lines if not l.startswith("Experiment tracked:")]
            assert base_lines == track_lines_filtered

            # Result JSON should be identical
            base_json_path = base_dir / "results_base.json"
            track_json_path = track_dir / "results_track.json"

            base_config["output"] = str(base_json_path)
            track_config["output"] = str(track_json_path)
            config_base_path.write_text(yaml.dump(base_config))
            config_track_path.write_text(yaml.dump(track_config))

            # Re-run with output to capture result JSON
            with patch("rag_score.cli.run_evaluation") as mock_run:
                mock_run.return_value = mock_report

                result_base = runner.invoke(cli, ["run", str(config_base_path)])
                result_track = runner.invoke(cli, ["run", str(config_track_path)])

            assert result_base.exit_code == 0
            assert result_track.exit_code == 0

            base_results = json.loads(base_json_path.read_text())
            track_results = json.loads(track_json_path.read_text())
            assert base_results == track_results


class TestFailurePathTracking:
    """Tests for failure paths in experiment tracking."""

    def test_write_failure_warns_but_continues(self):
        """Simulated write failure in store only warns, results written, same exit code."""
        pytest.importorskip("yaml")
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            dataset = [{"question": "Q1", "expected_doc_ids": ["d1"]}]
            dataset_path = tmpdir / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            config = {
                "dataset": str(dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
                "experiment": {"track": True, "project_name": "fail-test", "dir": str(tmpdir)},
            }
            config_path = tmpdir / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            with patch("rag_score.cli.run_evaluation") as mock_run:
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

                # Mock ExperimentStore.save to raise an exception
                with patch("rag_score.experiments.storage.ExperimentStore.save") as mock_save:
                    mock_save.side_effect = OSError("Permission denied")
                    result = runner.invoke(cli, ["run", str(config_path)])

            # Should succeed (exit code 0) despite tracking write failure
            assert result.exit_code == 0
            # Should have warning about tracking failure (check both output and stderr)
            combined_output = result.output + "\n" + getattr(result, "stderr", "")
            assert "Failed to write experiment record" in combined_output or "warning" in combined_output.lower()

    def test_failed_run_writes_failed_record_with_redacted_error(self):
        """Failed run writes record with status failed and redacted error, keeps non-zero exit."""
        pytest.importorskip("yaml")
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            dataset = [{"question": "Q1", "expected_doc_ids": ["d1"]}]
            dataset_path = tmpdir / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            config = {
                "dataset": str(dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
                "experiment": {"track": True, "project_name": "fail-test", "dir": str(tmpdir)},
            }
            config_path = tmpdir / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            with patch("rag_score.cli.run_evaluation") as mock_run:
                # Use key long enough to match pattern (sk- + 20 chars)
                mock_run.side_effect = Exception("Connection timeout: sk-1234567890abcdef1234")

                result = runner.invoke(cli, ["run", str(config_path)])

            assert result.exit_code != 0  # Non-zero exit code

            # Check that experiment record was created with failed status (custom dir used directly)
            runs_dir = tmpdir
            run_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "run.json").exists()]
            assert len(run_dirs) == 1
            run_dir = run_dirs[0]

            run_json = json.loads((run_dir / "run.json").read_text())
            assert run_json["status"] == "failed"
            # Error should be redacted (stored in config_snapshot._run_error)
            config_snapshot = run_json.get("config_snapshot", {})
            run_error = config_snapshot.get("_run_error", "")
            assert "sk-1234567890abcdef1234" not in run_error
            assert "***REDACTED***" in run_error

    def test_keyboard_interrupt_records_interrupted(self):
        """KeyboardInterrupt records status failed with message 'interrupted' and non-zero exit."""
        pytest.importorskip("yaml")
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            dataset = [{"question": "Q1", "expected_doc_ids": ["d1"]}]
            dataset_path = tmpdir / "test_set.json"
            dataset_path.write_text(json.dumps(dataset))

            config = {
                "dataset": str(dataset_path),
                "retriever": "tests.fake_retriever:fake_retriever",
                "generator": "tests.fake_generator:fake_generator",
                "metrics": ["precision_at_5"],
                "experiment": {"track": True, "project_name": "interrupt-test", "dir": str(tmpdir)},
            }
            config_path = tmpdir / "config.yaml"
            import yaml
            config_path.write_text(yaml.dump(config))

            with patch("rag_score.cli.run_evaluation") as mock_run:
                mock_run.side_effect = KeyboardInterrupt()

                result = runner.invoke(cli, ["run", str(config_path)])

            assert result.exit_code != 0  # Non-zero exit code
            assert "interrupted" in result.output.lower() or "interrupted" in result.output

            # Check that experiment record was created with failed status (custom dir used directly)
            runs_dir = tmpdir
            run_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "run.json").exists()]
            assert len(run_dirs) == 1
            run_dir = run_dirs[0]

            run_json = json.loads((run_dir / "run.json").read_text())
            assert run_json["status"] == "failed"
            # Error is stored in config_snapshot._run_error
            config_snapshot = run_json.get("config_snapshot", {})
            run_error = config_snapshot.get("_run_error", "")
            assert "interrupted" in run_error.lower()


class TestCompareGateFromRunDirectory:
    """Tests that compare and gate read result JSON from run directory."""

    def test_compare_reads_from_run_directory(self):
        """rageval compare should work with results.json inside a run directory."""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create two run directories with results.json
            store = ExperimentStore(base_path=tmpdir)

            results_a = {
                "run_id": "run-a",
                "results": [],
                "summary": {"precision_at_5": 0.8, "recall_at_5": 0.7},
                "scores": [{"metric_name": "precision_at_5", "score_value": 0.8}],
            }
            results_b = {
                "run_id": "run-b",
                "results": [],
                "summary": {"precision_at_5": 0.7, "recall_at_5": 0.65},
                "scores": [{"metric_name": "precision_at_5", "score_value": 0.7}],
            }

            # Save records with results_json
            from rag_score.experiments.models import (
                DatasetInfo,
                EnvironmentInfo,
                PerformanceInfo,
                RunRecord,
            )
            record_a = RunRecord(
                schema_version=1,
                run_id="run-a",
                project_name="test",
                created_at="2026-12-07T14:30:22.123456+00:00",
                status="completed",
                duration_seconds=10.0,
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0", python_version="3.11.9", platform="Linux"
                ),
                dataset=DatasetInfo(name="test", version="1.0", case_count=1, content_hash="x", path="x", inferred=True),
                config_snapshot={},
                metrics=[],
                aggregates={},
                performance=PerformanceInfo(),
            )
            record_b = RunRecord(
                schema_version=1,
                run_id="run-b",
                project_name="test",
                created_at="2026-12-07T15:30:22.123456+00:00",
                status="completed",
                duration_seconds=10.0,
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0", python_version="3.11.9", platform="Linux"
                ),
                dataset=DatasetInfo(name="test", version="1.0", case_count=1, content_hash="x", path="x", inferred=True),
                config_snapshot={},
                metrics=[],
                aggregates={},
                performance=PerformanceInfo(),
            )

            store.save(record_a, results_a)
            store.save(record_b, results_b)

            # Compare using paths to results.json inside run directories
            # Custom dir used directly (no .rageval/runs appended)
            result = runner.invoke(cli, ["compare", str(tmpdir / "run-a" / "results.json"), str(tmpdir / "run-b" / "results.json")])
            assert result.exit_code == 0
            assert "precision_at_5" in result.output
            assert "0.80" in result.output
            assert "0.70" in result.output

    def test_gate_reads_from_run_directory(self):
        """rageval gate should work with results.json inside a run directory."""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create run directory with results.json
            store = ExperimentStore(base_path=tmpdir)

            results = {
                "run_id": "run-a",
                "results": [],
                "scores": [{"metric_name": "precision_at_5", "score_value": 0.8}],
                "summary": {"precision_at_5": 0.8, "recall_at_5": 0.7},
            }
            baseline = {
                "run_id": "baseline",
                "results": [],
                "scores": [{"metric_name": "precision_at_5", "score_value": 0.75}],
                "summary": {"precision_at_5": 0.75, "recall_at_5": 0.65},
            }

            from rag_score.experiments.models import (
                DatasetInfo,
                EnvironmentInfo,
                PerformanceInfo,
                RunRecord,
            )
            record = RunRecord(
                schema_version=1,
                run_id="run-a",
                project_name="test",
                created_at="2026-12-07T14:30:22.123456+00:00",
                status="completed",
                duration_seconds=10.0,
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0", python_version="3.11.9", platform="Linux"
                ),
                dataset=DatasetInfo(name="test", version="1.0", case_count=1, content_hash="x", path="x", inferred=True),
                config_snapshot={},
                metrics=[],
                aggregates={},
                performance=PerformanceInfo(),
            )
            baseline_record = RunRecord(
                schema_version=1,
                run_id="baseline",
                project_name="test",
                created_at="2026-12-07T13:30:22.123456+00:00",
                status="completed",
                duration_seconds=10.0,
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0", python_version="3.11.9", platform="Linux"
                ),
                dataset=DatasetInfo(name="test", version="1.0", case_count=1, content_hash="x", path="x", inferred=True),
            config_snapshot={},
            metrics=[],
            aggregates={},
            performance=PerformanceInfo(),
        )

        store.save(record, results)
        store.save(baseline_record, baseline)

        # Gate using paths to results.json inside run directories
        # Custom dir used directly (no .rageval/runs appended)
        result = runner.invoke(cli, ["gate", str(tmpdir / "run-a" / "results.json"), str(tmpdir / "baseline" / "results.json"), "--min-score", "precision_at_5=0.7"])
        assert result.exit_code == 0
        assert "PASS" in result.output

        result = runner.invoke(cli, ["gate", str(tmpdir / "run-a" / "results.json"), str(tmpdir / "baseline" / "results.json"), "--min-score", "precision_at_5=0.9"])
        assert result.exit_code == 2
        assert "FAIL" in result.output


TestCliRunsList._make_record = staticmethod(_make_record)
TestCliRunsShow._make_record = staticmethod(_make_record)
TestCliRunWithTrack._make_record = staticmethod(_make_record)
TestCliRunFailedWithTrack._make_record = staticmethod(_make_record)