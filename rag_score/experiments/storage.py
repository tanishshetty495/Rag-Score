"""File-based storage for experiment run records.

Provides atomic writes, collision detection, and deterministic JSON output.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from rag_score.experiments.models import RunRecord

# Per-case scores filename inside run directory
PER_CASE_SCORES_FILENAME = "per_case_scores.json"


def validate_run_id(run_id: str) -> str:
    """Validate run ID is filesystem-safe and safe for path operations.

    This validation prevents directory traversal, reserved names, and
    other filesystem issues.

    Args:
        run_id: The run ID to validate.

    Returns:
        The validated run_id (unchanged if valid).

    Raises:
        ValueError: If the run_id is invalid.
    """
    if not run_id or not run_id.strip():
        raise ValueError("run_id must be non-empty")

    # Check for path separators
    if "/" in run_id or "\\" in run_id:
        raise ValueError("run_id must not contain path separators")

    # Check for directory traversal
    if ".." in run_id:
        raise ValueError("run_id must not contain '..'")

    # Check for Windows reserved names
    reserved = {
        "con", "prn", "aux", "nul",
        "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9",
        "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
    }
    if run_id.lower() in reserved:
        raise ValueError(f"run_id '{run_id}' is a reserved name")

    # Check for colons (Windows)
    if ":" in run_id:
        raise ValueError("run_id must not contain ':'")

    # Length cap
    if len(run_id) > 100:
        raise ValueError("run_id must not exceed 100 characters")

    # Safe characters only
    if not re.match(r"^[A-Za-z0-9._-]+$", run_id):
        raise ValueError("run_id may only contain alphanumerics, underscore, hyphen, and dot")

    return run_id


class RunDirectoryExistsError(OSError):
    """Raised when a run directory already exists (collision)."""


class ExperimentStore:
    """File-based store for RunRecord objects.

    Each run is stored in its own directory under the base path:
    <base_path>/<run_id>/run.json
    <base_path>/<run_id>/results.json  (copy of the original result JSON)

    Writes are atomic: a temporary directory is created, files are written,
    then the directory is renamed into place. This prevents partial writes
    and ensures no existing run is ever overwritten.
    """

    def __init__(self, base_path: str | Path | None = None):
        """Initialize the store.

        Args:
            base_path: Root directory for run storage. Defaults to
                ".rageval/runs" relative to the current working directory.
        """
        if base_path is None:
            base_path = Path.cwd() / ".rageval" / "runs"
        self.base_path = Path(base_path).resolve()
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _run_dir(self, run_id: str) -> Path:
        """Get the directory path for a run ID."""
        validate_run_id(run_id)
        return self.base_path / run_id

    def _run_file(self, run_id: str) -> Path:
        """Get the run.json file path for a run ID."""
        validate_run_id(run_id)
        return self._run_dir(run_id) / "run.json"

    def _results_file(self, run_id: str) -> Path:
        """Get the results.json file path for a run ID."""
        validate_run_id(run_id)
        return self._run_dir(run_id) / "results.json"

    def _claim_run_directory(self, run_id: str) -> Path:
        """Atomically claim a run directory.

        Creates the directory without exist_ok, so if it already exists
        (from a concurrent run or a previous collision), we fail immediately.

        Returns:
            The created directory path.

        Raises:
            RunDirectoryExistsError: If the directory already exists.
        """
        run_dir = self._run_dir(run_id)
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as e:
            raise RunDirectoryExistsError(
                f"Run directory already exists: {run_dir}"
            ) from e
        return run_dir

    def _write_json_atomic(self, file_path: Path, data: dict[str, Any]) -> None:
        """Write JSON to a file atomically using a temp file + rename."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        # Use a temp file in the same directory for atomic rename
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=file_path.parent,
            delete=False,
            suffix=".tmp",
        ) as tmp:
            json.dump(
                data,
                tmp,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)

        try:
            # Atomic rename (on POSIX and Windows with replace)
            os.replace(tmp_path, file_path)
        except Exception:
            # Clean up temp file on failure
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise

    def save(
        self,
        record: RunRecord,
        results_json: dict[str, Any] | None = None,
        per_case_scores: dict[str, dict[str, float]] | None = None,
    ) -> Path:
        """Save a run record atomically.

        Args:
            record: The RunRecord to save.
            results_json: Optional original results JSON to store alongside
                for compatibility with `rageval compare` and `rageval gate`.
            per_case_scores: Optional per-case scores mapping case_id -> {metric_name: score}
                for paired comparison. Written to per_case_scores.json.

        Returns:
            The path to the created run directory.

        Raises:
            RunDirectoryExistsError: If a run with this ID already exists.
        """
        run_dir = self._claim_run_directory(record.run_id)
        try:
            # Write run.json
            self._write_json_atomic(
                self._run_file(record.run_id),
                record.model_dump(mode="json", by_alias=True, exclude_none=False),
            )

            # Write results.json if provided
            if results_json is not None:
                self._write_json_atomic(
                    self._results_file(record.run_id),
                    results_json,
                )

            # Write per_case_scores.json if provided
            if per_case_scores is not None:
                self._write_json_atomic(
                    self._per_case_scores_file(record.run_id),
                    per_case_scores,
                )

            return run_dir
        except Exception:
            # Clean up on any failure - remove the entire run directory
            try:
                shutil.rmtree(run_dir)
            except OSError:
                pass
            raise

    def _per_case_scores_file(self, run_id: str) -> Path:
        """Get the per_case_scores.json file path for a run ID."""
        validate_run_id(run_id)
        return self._run_dir(run_id) / PER_CASE_SCORES_FILENAME

    def load(self, run_id: str) -> RunRecord:
        """Load a run record by ID.

        Args:
            run_id: The run ID to load.

        Returns:
            The RunRecord.

        Raises:
            FileNotFoundError: If the run doesn't exist.
        """
        run_file = self._run_file(run_id)
        if not run_file.exists():
            raise FileNotFoundError(f"Run not found: {run_id}")

        with open(run_file, encoding="utf-8") as f:
            data = json.load(f)

        return RunRecord.model_validate(data)

    def load_results_json(self, run_id: str) -> dict[str, Any] | None:
        """Load the original results.json for a run.

        Args:
            run_id: The run ID.

        Returns:
            The results JSON dict, or None if not present.
        """
        results_file = self._results_file(run_id)
        if not results_file.exists():
            return None

        with open(results_file, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else None

    def list(
        self,
        project_name: str | None = None,
        limit: int | None = None,
    ) -> list[RunRecord]:
        """List all runs, newest first.

        Args:
            project_name: Optional filter by project name.
            limit: Maximum number of runs to return.

        Returns:
            List of RunRecord objects, sorted by created_at descending.
        """
        runs: list[RunRecord] = []

        for run_dir in self.base_path.iterdir():
            if not run_dir.is_dir():
                continue

            run_file = run_dir / "run.json"
            if not run_file.exists():
                # Skip corrupt/partial directories with a warning
                import warnings
                warnings.warn(f"Skipping partial run directory (no run.json): {run_dir}")
                continue

            try:
                with open(run_file, encoding="utf-8") as f:
                    data = json.load(f)
                record = RunRecord.model_validate(data)

                if project_name is not None and record.project_name != project_name:
                    continue

                runs.append(record)
            except (json.JSONDecodeError, ValueError) as e:
                # Skip corrupt run files with a warning
                import warnings
                warnings.warn(f"Skipping corrupt run file {run_file}: {e}")
                continue

        # Sort newest first
        runs.sort(key=lambda r: r.created_at, reverse=True)

        if limit is not None:
            runs = runs[:limit]

        return runs

    def exists(self, run_id: str) -> bool:
        """Check if a run exists."""
        return self._run_file(run_id).exists()

    def delete(self, run_id: str) -> bool:
        """Delete a run (for testing/admin only - not exposed in CLI).

        Args:
            run_id: The run ID to delete.

        Returns:
            True if deleted, False if not found.
        """
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            return False

        shutil.rmtree(run_dir)
        return True