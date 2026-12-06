"""Benchmark dataset validation.

Experimental: API may change without notice.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag_score.datasets.models import BenchmarkDataset


@dataclass(frozen=True)
class ValidationReport:
    """Result of dataset validation.

    Attributes:
        is_valid: True if no errors (warnings are allowed)
        errors: List of error messages (validation fails if non-empty)
        warnings: List of warning messages (validation passes but issues reported)
        case_count: Number of cases in the dataset
    """

    is_valid: bool
    errors: list[str]
    warnings: list[str]
    case_count: int

    def __bool__(self) -> bool:
        return self.is_valid


def validate_dataset(dataset: BenchmarkDataset) -> ValidationReport:
    """Validate a benchmark dataset comprehensively.

    Collects ALL errors and warnings before returning.

    Args:
        dataset: The dataset to validate

    Returns:
        ValidationReport with all issues
    """
    errors, warnings = dataset.validate_all()

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        case_count=len(dataset.cases),
    )


def validate_file(path: str | Path) -> ValidationReport:
    """Validate a benchmark dataset file.

    Args:
        path: Path to the dataset file

    Returns:
        ValidationReport with all issues
    """
    from rag_score.datasets.loader import load_benchmark_dataset

    dataset = load_benchmark_dataset(path)
    return validate_dataset(dataset)