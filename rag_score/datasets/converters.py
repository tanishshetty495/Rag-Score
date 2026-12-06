"""Conversion helpers between benchmark format and other formats.

Experimental: API may change without notice.
"""

from __future__ import annotations

from rag_score.core.case import EvaluationCase
from rag_score.core.types import TestCase
from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset


def benchmark_case_to_evaluation_case(case: BenchmarkCase) -> EvaluationCase:
    """Convert BenchmarkCase to EvaluationCase.

    Preserves all fields, mapping aliases appropriately.
    """
    return EvaluationCase(
        id=case.id,
        question=case.question,
        contexts=case.expected_doc_ids,  # expected_doc_ids -> contexts (retrieved doc IDs)
        answer=None,  # EvaluationCase doesn't have a reference/answer field directly
        reference=case.reference,  # ground_truth_answer -> reference
        metadata=dict(case.metadata),
    )


def benchmark_case_to_test_case(case: BenchmarkCase) -> TestCase:
    """Convert BenchmarkCase to legacy TestCase.

    Preserves test_case_id, expected_doc_ids, difficulty_category, and metadata.
    """
    return TestCase(
        test_case_id=case.id,
        dataset_name="benchmark",
        question=case.question,
        ground_truth_answer=case.reference,
        expected_doc_ids=case.expected_doc_ids,
        difficulty_category=case.difficulty_category,
        metadata=dict(case.metadata),
    )


def evaluation_case_to_benchmark_case(eval_case: EvaluationCase) -> BenchmarkCase:
    """Convert EvaluationCase to BenchmarkCase.

    Note: EvaluationCase has `contexts` (retrieved) not `expected_doc_ids`.
    We store contexts as expected_doc_ids.
    """
    # EvaluationCase.question can be None, but BenchmarkCase requires non-empty str
    # Fall back to task or empty string (will be caught by validator if empty)
    question = eval_case.question or eval_case.task or ""
    return BenchmarkCase(
        id=eval_case.id,
        question=question,
        reference=eval_case.reference,
        expected_doc_ids=eval_case.contexts,
        relevant_context=[],  # No passage text in EvaluationCase
        difficulty_category=None,  # Not in EvaluationCase
        metadata=dict(eval_case.metadata),
    )


def convert_test_case_to_benchmark_case(test_case: TestCase) -> BenchmarkCase:
    """Convert legacy TestCase to BenchmarkCase.

    Preserves test_case_id, expected_doc_ids, difficulty_category, and metadata.
    """
    return BenchmarkCase(
        id=test_case.test_case_id,
        question=test_case.question,
        reference=test_case.ground_truth_answer,
        expected_doc_ids=test_case.expected_doc_ids,
        relevant_context=[],  # Legacy TestCase doesn't have passage text
        difficulty_category=test_case.difficulty_category,
        metadata=dict(test_case.metadata),
    )


def benchmark_dataset_to_test_cases(dataset: BenchmarkDataset) -> list[TestCase]:
    """Convert all cases in a BenchmarkDataset to TestCase list.

    Used by load_dataset() for backward compatibility with rageval run.
    """
    return [benchmark_case_to_test_case(case) for case in dataset.cases]