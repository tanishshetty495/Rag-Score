"""Benchmark dataset module (Experimental).

This module provides versioned benchmark dataset format with:
- Pydantic v2 models (BenchmarkDataset, BenchmarkCase)
- Loading from multiple formats (benchmark, legacy list, synthesize output)
- Saving with deterministic key order
- Content hash for dataset identity
- Comprehensive validation
- Deterministic train/eval split with stratification
- Conversion to/from EvaluationCase and TestCase
- CLI commands: validate, info, split, convert
"""

from __future__ import annotations

from rag_score.datasets.cli import benchmark_group
from rag_score.datasets.converters import (
    benchmark_case_to_evaluation_case,
    benchmark_case_to_test_case,
    benchmark_dataset_to_test_cases,
    convert_test_case_to_benchmark_case,
    evaluation_case_to_benchmark_case,
)
from rag_score.datasets.loader import load_benchmark_dataset
from rag_score.datasets.models import KNOWN_DIFFICULTY_CATEGORIES, BenchmarkCase, BenchmarkDataset
from rag_score.datasets.saver import save_benchmark_dataset
from rag_score.datasets.split import split_dataset, verify_split
from rag_score.datasets.validation import ValidationReport, validate_dataset, validate_file

__all__ = [
    "KNOWN_DIFFICULTY_CATEGORIES",
    "BenchmarkCase",
    "BenchmarkDataset",
    "ValidationReport",
    "benchmark_case_to_evaluation_case",
    "benchmark_case_to_test_case",
    "benchmark_dataset_to_test_cases",
    "benchmark_group",
    "convert_test_case_to_benchmark_case",
    "evaluation_case_to_benchmark_case",
    "load_benchmark_dataset",
    "save_benchmark_dataset",
    "split_dataset",
    "validate_dataset",
    "validate_file",
    "verify_split",
]