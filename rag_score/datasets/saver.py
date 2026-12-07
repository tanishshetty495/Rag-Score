"""Benchmark dataset saving utilities.

Experimental: API may change without notice.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag_score.datasets.models import BenchmarkDataset


def save_benchmark_dataset(
    dataset: BenchmarkDataset,
    path: str | Path,
    *,
    force: bool = False,
) -> None:
    """Save a benchmark dataset to a file.

    Uses deterministic key order for reproducible output.

    Args:
        dataset: The dataset to save
        path: Output file path (.json, .yaml, .yml)
        force: If True, overwrite existing file. If False, raise if file exists.

    Raises:
        FileExistsError: If file exists and force=False
        ImportError: If YAML output requested without pyyaml installed
    """
    path = Path(path)

    if path.exists() and not force:
        raise FileExistsError(f"Output file exists: {path}. Use --force to overwrite.")

    # Prepare data with deterministic ordering
    data = dataset.model_dump(
        mode="json",
        by_alias=True,
        exclude_none=True,
        exclude_unset=False,
    )

    # Ensure cases are sorted by id for deterministic output
    if "cases" in data:
        data["cases"] = sorted(data["cases"], key=lambda c: c["id"])

    # Ensure metadata dicts have sorted keys
    if "metadata" in data and isinstance(data["metadata"], dict):
        data["metadata"] = dict(sorted(data["metadata"].items()))

    for case in data.get("cases", []):
        if "metadata" in case and isinstance(case["metadata"], dict):
            case["metadata"] = dict(sorted(case["metadata"].items()))

    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "pyyaml is required to save YAML files. Install with: pip install pyyaml"
            ) from e
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, sort_keys=True, allow_unicode=True)
    else:
        # JSON with deterministic formatting
        json_str = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(json_str)