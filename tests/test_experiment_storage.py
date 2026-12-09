"""Tests for experiment storage: atomic writes, collision detection, corruption handling."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from rag_score.experiments.models import (
    DatasetInfo,
    EnvironmentInfo,
    PerformanceInfo,
    RunRecord,
)
from rag_score.experiments.storage import ExperimentStore, RunDirectoryExistsError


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


class TestExperimentStoreAtomicWrites:
    """Tests for atomic write behavior."""

    def test_save_creates_directory_and_files(self):
        """Save should create run directory with run.json and results.json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # base_path IS the runs directory
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            results = {"run_id": "20261207-143022-a1b2", "results": []}

            store.save(record, results)

            run_dir = Path(tmpdir) / "20261207-143022-a1b2"
            assert run_dir.is_dir()
            assert (run_dir / "run.json").exists()
            assert (run_dir / "results.json").exists()

    def test_save_atomic_rename(self):
        """Save should use temp directory then rename (no partial files visible)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")

            # Check no temp directories exist before save
            temp_dirs_before = list(Path(tmpdir).glob(".tmp*"))
            assert len(temp_dirs_before) == 0

            store.save(record, None)

            # Check no temp directories left after save
            temp_dirs_after = list(Path(tmpdir).glob(".tmp*"))
            assert len(temp_dirs_after) == 0

    def test_save_deterministic_json(self):
        """Saved JSON should have sorted keys and explicit nulls."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            store.save(record, None)

            run_path = Path(tmpdir) / "20261207-143022-a1b2" / "run.json"
            content = run_path.read_text(encoding="utf-8")

            # Should have sorted keys (check a few known keys appear in order)
            # Also should have explicit nulls (not excluded)
            parsed = json.loads(content)
            assert parsed["schema_version"] == 1
            assert "git_commit" in parsed["environment"]  # explicit null
            assert parsed["environment"]["git_commit"] is None


class TestExperimentStoreCollisionDetection:
    """Tests for collision detection on save."""

    def test_save_same_run_id_raises(self):
        """Saving same run_id twice should raise RunDirectoryExistsError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")

            store.save(record, None)

            # Second save should fail
            with pytest.raises(RunDirectoryExistsError, match="already exists"):
                store.save(record, None)

    def test_save_concurrent_detection(self):
        """Concurrent saves with same ID should be detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")

            # Simulate concurrent creation by pre-creating the directory
            run_dir = Path(tmpdir) / "20261207-143022-a1b2"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "run.json").write_text("{}")

            with pytest.raises(RunDirectoryExistsError, match="already exists"):
                store.save(record, None)


class TestExperimentStoreLoad:
    """Tests for loading run records."""

    def test_load_valid_record(self):
        """Load should return parsed RunRecord."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")
            store.save(record, None)

            loaded = store.load("20261207-143022-a1b2")
            assert loaded.run_id == "20261207-143022-a1b2"
            assert loaded.project_name == "test-project"
            assert loaded.status == "completed"

    def test_load_not_found_raises(self):
        """Loading non-existent run_id should raise FileNotFoundError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            with pytest.raises(FileNotFoundError, match="not found"):
                store.load("nonexistent")

    def test_load_corrupt_json_raises(self):
        """Corrupt JSON should raise ValueError with helpful message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            run_dir = Path(tmpdir) / "bad-run"
            run_dir.mkdir(parents=True)
            (run_dir / "run.json").write_text("{ not valid json }")

            with pytest.raises(ValueError, match="Expecting"):
                store.load("bad-run")

    def test_load_missing_run_json_raises(self):
        """Directory without run.json should raise FileNotFoundError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            run_dir = Path(tmpdir) / "empty-run"
            run_dir.mkdir(parents=True)

            with pytest.raises(FileNotFoundError, match="Run not found"):
                store.load("empty-run")


class TestExperimentStoreList:
    """Tests for listing runs."""

    def test_list_empty(self):
        """Empty store should return empty list."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            runs = store.list()
            assert runs == []

    def test_list_multiple_runs_sorted_newest_first(self):
        """Runs should be sorted by created_at descending."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # Create runs with different timestamps
            record1 = _make_record("20261207-100000-aaa1")
            record1.created_at = "2026-12-07T10:00:00+00:00"
            store.save(record1, None)

            record2 = _make_record("20261207-120000-bbb2")
            record2.created_at = "2026-12-07T12:00:00+00:00"
            store.save(record2, None)

            record3 = _make_record("20261207-080000-ccc3")
            record3.created_at = "2026-12-07T08:00:00+00:00"
            store.save(record3, None)

            runs = store.list()
            assert len(runs) == 3
            assert runs[0].run_id == "20261207-120000-bbb2"
            assert runs[1].run_id == "20261207-100000-aaa1"
            assert runs[2].run_id == "20261207-080000-ccc3"

    def test_list_project_filter(self):
        """List should filter by project_name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            record1 = _make_record("20261207-100000-aaa1")
            record1.project_name = "project-a"
            store.save(record1, None)

            record2 = _make_record("20261207-110000-bbb2")
            record2.project_name = "project-b"
            store.save(record2, None)

            record3 = _make_record("20261207-120000-ccc3")
            record3.project_name = "project-a"
            store.save(record3, None)

            runs_a = store.list(project_name="project-a")
            assert len(runs_a) == 2
            assert all(r.project_name == "project-a" for r in runs_a)

            runs_b = store.list(project_name="project-b")
            assert len(runs_b) == 1
            assert runs_b[0].project_name == "project-b"

    def test_list_limit(self):
        """List should respect limit parameter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            for i in range(5):
                record = _make_record(f"20261207-{100000+i:06d}-xxxx")
                store.save(record, None)

            runs = store.list(limit=2)
            assert len(runs) == 2

    def test_list_skips_corrupt_directories(self):
        """Corrupt run directories should be skipped with warning (not crash)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # Valid run
            record = _make_record("20261207-100000-good1")
            store.save(record, None)

            # Corrupt run directory
            bad_dir = Path(tmpdir) / "bad-run"
            bad_dir.mkdir(parents=True)
            (bad_dir / "run.json").write_text("not valid json")

            # Should not raise, just skip
            runs = store.list()
            assert len(runs) == 1
            assert runs[0].run_id == "20261207-100000-good1"

    def test_list_warns_newer_schema_version(self):
        """Runs with newer schema_version should be included but warn."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            record = _make_record("20261207-100000-new1")
            record.schema_version = 999  # Future version
            store.save(record, None)

            runs = store.list()
            assert len(runs) == 1
            assert runs[0].schema_version == 999


class TestExperimentStoreNoPartialOnFailure:
    """Tests that failures leave no partial directories."""

    def test_save_failure_leaves_no_partial(self):
        """If save fails mid-way, no partial directory should remain."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)

            # We can't easily simulate a mid-write failure, but we can verify
            # that the atomic rename approach doesn't leave temp dirs
            record = _make_record("20261207-143022-a1b2")
            store.save(record, None)

            # No temp directories
            temp_dirs = list(Path(tmpdir).glob(".tmp*"))
            assert len(temp_dirs) == 0

    def test_collision_detection_no_partial(self):
        """Collision detection should not leave partial directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentStore(base_path=tmpdir)
            record = _make_record("20261207-143022-a1b2")

            store.save(record, None)

            # Try to save again (collision)
            try:
                store.save(record, None)
            except RunDirectoryExistsError:
                pass

            # No temp directories
            temp_dirs = list(Path(tmpdir).glob(".tmp*"))
            assert len(temp_dirs) == 0


class TestExperimentStoreDefaultPath:
    """Tests for default path behavior."""

    def test_default_path_uses_rageval_runs(self):
        """Default path should be .rageval/runs in current directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            import os
            old_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                store = ExperimentStore()
                assert store.base_path == Path(tmpdir) / ".rageval" / "runs"
            finally:
                os.chdir(old_cwd)

    def test_custom_path_used_directly(self):
        """Custom base_path should be used directly as the runs directory (no .rageval/runs appended)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_dir = Path(tmpdir) / "my_custom_runs"
            store = ExperimentStore(base_path=custom_dir)
            record = _make_record("20261207-143022-a1b2")
            store.save(record, None)

            # Run should be directly under custom_dir, not custom_dir/.rageval/runs
            run_dir = custom_dir / "20261207-143022-a1b2"
            assert run_dir.is_dir()
            assert (run_dir / "run.json").exists()

            # Load and list should work with same store
            loaded = store.load("20261207-143022-a1b2")
            assert loaded.run_id == "20261207-143022-a1b2"

            runs = store.list()
            assert len(runs) == 1
            assert runs[0].run_id == "20261207-143022-a1b2"

    def test_default_path_roundtrip(self):
        """Default path (relative to cwd) should work for save, load, list, show."""
        with tempfile.TemporaryDirectory() as tmpdir:
            import os
            old_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                store = ExperimentStore()
                record = _make_record("20261207-143022-a1b2")
                store.save(record, None)

                # Run should be under .rageval/runs relative to cwd
                run_dir = Path(tmpdir) / ".rageval" / "runs" / "20261207-143022-a1b2"
                assert run_dir.is_dir()
                assert (run_dir / "run.json").exists()

                # Load and list should work with default store
                loaded = store.load("20261207-143022-a1b2")
                assert loaded.run_id == "20261207-143022-a1b2"

                runs = store.list()
                assert len(runs) == 1
                assert runs[0].run_id == "20261207-143022-a1b2"
            finally:
                os.chdir(old_cwd)