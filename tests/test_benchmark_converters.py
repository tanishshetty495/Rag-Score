"""Tests for benchmark dataset converters."""

from __future__ import annotations

from rag_score.core.case import EvaluationCase
from rag_score.core.types import TestCase
from rag_score.datasets.converters import (
    benchmark_case_to_evaluation_case,
    benchmark_case_to_test_case,
    benchmark_dataset_to_test_cases,
    convert_test_case_to_benchmark_case,
    evaluation_case_to_benchmark_case,
)
from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset


class TestBenchmarkCaseToEvaluationCase:
    def test_conversion_preserves_fields(self) -> None:
        bench_case = BenchmarkCase(
            id="case-001",
            question="What is X?",
            reference="Answer X",
            expected_doc_ids=["doc1", "doc2"],
            relevant_context=["passage 1", "passage 2"],
            difficulty_category="easy",
            metadata={"source": "test"},
        )

        eval_case = benchmark_case_to_evaluation_case(bench_case)

        assert eval_case.id == "case-001"
        assert eval_case.question == "What is X?"
        assert eval_case.contexts == ["doc1", "doc2"]  # expected_doc_ids -> contexts
        assert eval_case.reference == "Answer X"
        assert eval_case.metadata == {"source": "test"}

    def test_conversion_with_none_fields(self) -> None:
        bench_case = BenchmarkCase(id="c1", question="Q?")
        eval_case = benchmark_case_to_evaluation_case(bench_case)

        assert eval_case.id == "c1"
        assert eval_case.question == "Q?"
        assert eval_case.contexts == []
        assert eval_case.reference is None
        assert eval_case.metadata == {}

    def test_round_trip_benchmark_to_eval_to_benchmark(self) -> None:
        original = BenchmarkCase(
            id="c1",
            question="Q?",
            reference="A",
            expected_doc_ids=["d1"],
            relevant_context=["passage 1"],
            difficulty_category="easy",
            metadata={"k": "v"},
        )

        eval_case = benchmark_case_to_evaluation_case(original)
        back = evaluation_case_to_benchmark_case(eval_case)

        assert back.id == original.id
        assert back.question == original.question
        assert back.reference == original.reference
        assert back.expected_doc_ids == original.expected_doc_ids
        # relevant_context is lost in EvaluationCase (not present)
        assert back.relevant_context == []
        # difficulty_category is lost in EvaluationCase (not present)
        assert back.difficulty_category is None
        assert back.metadata == original.metadata


class TestBenchmarkCaseToTestCase:
    def test_conversion_preserves_fields(self) -> None:
        bench_case = BenchmarkCase(
            id="case-001",
            question="What is X?",
            reference="Answer X",
            expected_doc_ids=["doc1", "doc2"],
            relevant_context=["passage 1", "passage 2"],
            difficulty_category="easy",
            metadata={"source": "test"},
        )

        test_case = benchmark_case_to_test_case(bench_case)

        assert test_case.test_case_id == "case-001"
        assert test_case.question == "What is X?"
        assert test_case.ground_truth_answer == "Answer X"
        assert test_case.expected_doc_ids == ["doc1", "doc2"]
        assert test_case.difficulty_category == "easy"
        assert test_case.metadata == {"source": "test"}
        assert test_case.dataset_name == "benchmark"

    def test_conversion_with_none_fields(self) -> None:
        bench_case = BenchmarkCase(id="c1", question="Q?")
        test_case = benchmark_case_to_test_case(bench_case)

        assert test_case.test_case_id == "c1"
        assert test_case.question == "Q?"
        assert test_case.ground_truth_answer is None
        assert test_case.expected_doc_ids == []
        assert test_case.difficulty_category is None
        assert test_case.metadata == {}

    def test_round_trip_benchmark_to_test_to_benchmark(self) -> None:
        original = BenchmarkCase(
            id="c1",
            question="Q?",
            reference="A",
            expected_doc_ids=["d1"],
            relevant_context=["passage 1"],
            difficulty_category="easy",
            metadata={"k": "v"},
        )

        test_case = benchmark_case_to_test_case(original)
        back = convert_test_case_to_benchmark_case(test_case)

        assert back.id == original.id
        assert back.question == original.question
        assert back.reference == original.reference
        assert back.expected_doc_ids == original.expected_doc_ids
        # relevant_context is not in legacy TestCase, so it's empty on round trip
        assert back.relevant_context == []
        assert back.difficulty_category == original.difficulty_category
        assert back.metadata == original.metadata


class TestEvaluationCaseToBenchmarkCase:
    def test_conversion_preserves_fields(self) -> None:
        eval_case = EvaluationCase(
            id="eval-001",
            question="What is X?",
            contexts=["doc1", "doc2"],
            answer="Answer X",
            reference="Reference X",
            metadata={"source": "eval"},
        )

        bench_case = evaluation_case_to_benchmark_case(eval_case)

        assert bench_case.id == "eval-001"
        assert bench_case.question == "What is X?"
        assert bench_case.expected_doc_ids == ["doc1", "doc2"]
        assert bench_case.relevant_context == []  # No passage text in EvaluationCase
        assert bench_case.reference == "Reference X"
        assert bench_case.metadata == {"source": "eval"}
        assert bench_case.difficulty_category is None

    def test_round_trip_eval_to_benchmark_to_eval(self) -> None:
        original = EvaluationCase(
            id="e1",
            question="Q?",
            contexts=["d1"],
            answer="A",
            reference="Ref",
            metadata={"k": "v"},
        )

        bench_case = evaluation_case_to_benchmark_case(original)
        back = benchmark_case_to_evaluation_case(bench_case)

        assert back.id == original.id
        assert back.question == original.question
        assert back.contexts == original.contexts
        assert back.reference == original.reference
        assert back.metadata == original.metadata


class TestTestCaseToBenchmarkCase:
    def test_conversion_preserves_fields(self) -> None:
        test_case = TestCase(
            test_case_id="tc-001",
            dataset_name="my_dataset",
            question="What is X?",
            ground_truth_answer="Answer X",
            expected_doc_ids=["doc1", "doc2"],
            difficulty_category="easy",
            metadata={"source": "test"},
        )

        bench_case = convert_test_case_to_benchmark_case(test_case)

        assert bench_case.id == "tc-001"
        assert bench_case.question == "What is X?"
        assert bench_case.reference == "Answer X"
        assert bench_case.expected_doc_ids == ["doc1", "doc2"]
        assert bench_case.relevant_context == []  # Legacy TestCase doesn't have passage text
        assert bench_case.difficulty_category == "easy"
        assert bench_case.metadata == {"source": "test"}

    def test_round_trip_test_to_benchmark_to_test(self) -> None:
        original = TestCase(
            test_case_id="tc1",
            dataset_name="ds",
            question="Q?",
            ground_truth_answer="A",
            expected_doc_ids=["d1"],
            difficulty_category="easy",
            metadata={"k": "v"},
        )

        bench_case = convert_test_case_to_benchmark_case(original)
        back = benchmark_case_to_test_case(bench_case)

        assert back.test_case_id == original.test_case_id
        assert back.question == original.question
        assert back.ground_truth_answer == original.ground_truth_answer
        assert back.expected_doc_ids == original.expected_doc_ids
        assert back.difficulty_category == original.difficulty_category
        assert back.metadata == original.metadata
        # dataset_name is hardcoded to "benchmark" in conversion
        assert back.dataset_name == "benchmark"


class TestBenchmarkDatasetToTestCases:
    def test_converts_all_cases(self) -> None:
        cases = [
            BenchmarkCase(id="c1", question="Q1", reference="A1"),
            BenchmarkCase(id="c2", question="Q2", reference="A2"),
        ]
        dataset = BenchmarkDataset(name="test", cases=cases)

        test_cases = benchmark_dataset_to_test_cases(dataset)

        assert len(test_cases) == 2
        assert test_cases[0].test_case_id == "c1"
        assert test_cases[1].test_case_id == "c2"
        assert test_cases[0].question == "Q1"
        assert test_cases[1].question == "Q2"

    def test_empty_dataset(self) -> None:
        # Empty dataset is caught by Pydantic at construction time
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            BenchmarkDataset(name="test", cases=[])