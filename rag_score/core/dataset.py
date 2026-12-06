"""Dataset loading — turns a user's test_set.json (or .yaml) into a list of
TestCase objects. Deliberately dumb and dependency-light: no schema
registry, no proprietary format. If it's JSON with the right keys, it works.

Also accepts benchmark format files (dict with schema_version, name, cases)
which are loaded via the datasets module and converted to TestCase.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_score.core.types import TestCase


def _is_benchmark_format(data: Any) -> bool:
    """Check if data is in benchmark format (dict with schema_version, name, cases)."""
    if not isinstance(data, dict):
        return False
    return "schema_version" in data and "name" in data and "cases" in data


def load_dataset(path: str | Path, dataset_name: str | None = None) -> list[TestCase]:
    """Load a list of TestCase from a .json or .yaml/.yml file.

    Accepts multiple formats:
    1. Legacy JSON/YAML list of test cases (original format)
    2. Benchmark format (dict with schema_version, name, cases)
    3. Synthesize output (list with test_case_id, dataset_name fields)

    Expected legacy JSON shape:
        [
          {
            "question": "...",
            "ground_truth_answer": "...",   # optional
            "expected_doc_ids": ["doc_1"],  # optional
            "difficulty_category": "easy"   # optional
          },
          ...
        ]

    Benchmark format:
        {
          "schema_version": 1,
          "name": "my_dataset",
          "version": "1.0.0",
          "cases": [
            {
              "id": "case-0001",
              "question": "...",
              "ground_truth_answer": "...",
              "expected_doc_ids": ["doc_1"],
              "difficulty_category": "easy"
            }
          ]
        }
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    inferred_name = dataset_name or path.stem

    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # optional dependency, only needed for YAML datasets
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "PyYAML is required to load .yaml datasets. "
                "Install it with: pip install rag-score[yaml]"
            ) from e
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    else:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

    # Check for benchmark format
    if _is_benchmark_format(raw):
        from rag_score.datasets import benchmark_dataset_to_test_cases, load_benchmark_dataset

        dataset = load_benchmark_dataset(path)
        return benchmark_dataset_to_test_cases(dataset)

    if not isinstance(raw, list):
        # ValueError, not TypeError, is intentional here - it's part of
        # this function's documented and tested contract (see
        # tests/test_dataset.py::test_non_list_json_raises), consistent
        # with the other validation errors load_dataset raises.
        raise ValueError(  # noqa: TRY004
            f"Dataset file {path} must contain a JSON/YAML list of test cases "
            f"or a benchmark format dict, got {type(raw).__name__}"
        )

    test_cases: list[TestCase] = []
    for i, row in enumerate(raw):
        if "question" not in row:
            raise ValueError(f"Row {i} in {path} is missing required field 'question'")
        row.setdefault("dataset_name", inferred_name)
        test_cases.append(TestCase(**row))

    return test_cases
