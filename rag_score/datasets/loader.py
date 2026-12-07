"""Benchmark dataset loading utilities.

Experimental: API may change without notice.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset


def _generate_case_id(index: int, prefix: str = "case") -> str:
    """Generate a deterministic case ID from position."""
    return f"{prefix}-{index:04d}"


def _load_json_or_yaml(path: Path) -> Any:
    """Load JSON or YAML file, auto-detecting format by extension."""
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "pyyaml is required to load YAML files. Install with: pip install pyyaml"
            ) from e
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    else:
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def _is_benchmark_format(data: Any) -> bool:
    """Check if data is already in benchmark format (has schema_version, name, cases)."""
    if not isinstance(data, dict):
        return False
    return "schema_version" in data and "name" in data and "cases" in data


def _is_legacy_list(data: Any) -> bool:
    """Check if data is a legacy plain list of cases."""
    return isinstance(data, list)


def _is_synthesize_output(data: Any) -> bool:
    """Check if data is from synthesize output (list of TestCase-like dicts with test_case_id)."""
    if not isinstance(data, list) or not data:
        return False
    # Synthesize output has test_case_id and dataset_name fields
    first = data[0]
    return isinstance(first, dict) and ("test_case_id" in first or "dataset_name" in first)


def _convert_legacy_case(raw: dict[str, Any], index: int) -> BenchmarkCase:
    """Convert a legacy case dict to BenchmarkCase."""
    # Use test_case_id if present, otherwise generate from position
    case_id = raw.get("test_case_id") or raw.get("id") or _generate_case_id(index)

    # Extract fields with aliases
    question = raw.get("question") or raw.get("task") or ""
    reference = raw.get("ground_truth_answer") or raw.get("reference") or raw.get("answer")
    expected_doc_ids = raw.get("expected_doc_ids") or []
    relevant_context = raw.get("relevant_context") or []
    difficulty_category = raw.get("difficulty_category")

    # Collect unknown fields into metadata
    known_fields = {
        "test_case_id",
        "id",
        "question",
        "task",
        "ground_truth_answer",
        "reference",
        "answer",
        "expected_doc_ids",
        "relevant_context",
        "difficulty_category",
        "dataset_name",
        "metadata",
    }
    metadata = {k: v for k, v in raw.items() if k not in known_fields}
    # Preserve original metadata if present
    if "metadata" in raw and isinstance(raw["metadata"], dict):
        metadata.update(raw["metadata"])

    return BenchmarkCase(
        id=case_id,
        question=question,
        reference=reference,
        expected_doc_ids=expected_doc_ids,
        relevant_context=relevant_context,
        difficulty_category=difficulty_category,
        metadata=metadata,
    )


def _convert_synthesize_case(raw: dict[str, Any], index: int) -> BenchmarkCase:
    """Convert a synthesize output case to BenchmarkCase."""
    # Synthesize output uses test_case_id and dataset_name
    case_id = raw.get("test_case_id") or raw.get("id") or _generate_case_id(index)

    question = raw.get("question") or ""
    reference = raw.get("ground_truth_answer")
    expected_doc_ids = raw.get("expected_doc_ids") or []
    relevant_context = raw.get("relevant_context") or []
    difficulty_category = raw.get("difficulty_category")

    # Collect unknown fields into metadata
    known_fields = {
        "test_case_id",
        "id",
        "question",
        "ground_truth_answer",
        "expected_doc_ids",
        "relevant_context",
        "difficulty_category",
        "dataset_name",
        "metadata",
    }
    metadata = {k: v for k, v in raw.items() if k not in known_fields}
    if "metadata" in raw and isinstance(raw["metadata"], dict):
        metadata.update(raw["metadata"])
    # Preserve dataset_name in metadata
    if "dataset_name" in raw:
        metadata["dataset_name"] = raw["dataset_name"]

    return BenchmarkCase(
        id=case_id,
        question=question,
        reference=reference,
        expected_doc_ids=expected_doc_ids,
        relevant_context=relevant_context,
        difficulty_category=difficulty_category,
        metadata=metadata,
    )


def load_benchmark_dataset(path: str | Path) -> BenchmarkDataset:
    """Load a benchmark dataset from a file.

    Accepts three formats:
    1. New benchmark format (dict with schema_version, name, cases)
    2. Legacy plain list of cases (auto-wrapped with warning)
    3. Synthesize output (list of TestCase dicts with test_case_id)

    Args:
        path: Path to the dataset file (.json, .yaml, .yml)

    Returns:
        BenchmarkDataset with validated cases

    Raises:
        ValueError: If the file format is not recognized or validation fails
        ImportError: If YAML file is loaded without pyyaml installed
    """
    path = Path(path)
    data = _load_json_or_yaml(path)

    if _is_benchmark_format(data):
        # New benchmark format - direct validation
        dataset = BenchmarkDataset.model_validate(data)
        return dataset

    if _is_synthesize_output(data):
        # Synthesize output format
        cases = [_convert_synthesize_case(case, i) for i, case in enumerate(data)]

        # Extract dataset name from first case's metadata or filename
        dataset_name = "synthesized"
        if data and "dataset_name" in data[0]:
            dataset_name = str(data[0]["dataset_name"])
        elif path.stem:
            dataset_name = path.stem

        # Check for legacy list warning
        warnings.warn(
            f"Loaded synthesize output format from {path}. "
            f"Consider converting to benchmark format with: rageval benchmark convert {path}",
            UserWarning,
            stacklevel=2,
        )

        return BenchmarkDataset(
            name=dataset_name,
            version="0.0.0",
            cases=cases,
        )

    if _is_legacy_list(data):
        # Legacy plain list format
        cases = [_convert_legacy_case(case, i) for i, case in enumerate(data)]

        # Use filename as dataset name
        dataset_name = path.stem or "legacy"

        # Warn about legacy format
        warnings.warn(
            f"Loaded legacy list format from {path}. "
            f"Consider converting to benchmark format with: rageval benchmark convert {path}",
            UserWarning,
            stacklevel=2,
        )

        return BenchmarkDataset(
            name=dataset_name,
            version="0.0.0",
            cases=cases,
        )

    raise ValueError(
        f"Unrecognized dataset format in {path}. "
        f"Expected benchmark format (dict with schema_version/name/cases), "
        f"legacy list, or synthesize output."
    )