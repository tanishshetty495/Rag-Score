"""Test that retrieval metrics produce identical scores via old (TestCase/EvalResult)
and new (EvaluationCase) paths.

Tests the 4 legacy metrics that support both paths:
- PrecisionAtK
- RecallAtK
- MRR
- NDCG

Note: HitRateAtK and ContextCoverage are new-style metrics (inherit from
core.metric.Metric) and only support the new EvaluationCase path.
"""

from __future__ import annotations

from rag_score.core.models import EvaluationCase, MetricResult
from rag_score.core.types import EvalResult, RetrievedChunk, TestCase
from rag_score.metrics.retrieval.mrr import MRR
from rag_score.metrics.retrieval.ndcg import NDCG
from rag_score.metrics.retrieval.precision_at_k import PrecisionAtK
from rag_score.metrics.retrieval.recall_at_k import RecallAtK


def make_test_data():
    """Create test data with known retrieval results."""
    # Test case with expected doc IDs
    test_case = TestCase(
        test_case_id="test-1",
        dataset_name="test_dataset",
        question="What is the capital of France?",
        ground_truth_answer="Paris",
        expected_doc_ids=["doc1", "doc2", "doc3"],
        metadata={},
    )

    # Retrieved chunks - some relevant, some not
    retrieved_context = [
        RetrievedChunk(doc_id="doc1", text="Paris is the capital of France.", score=0.9),
        RetrievedChunk(doc_id="doc4", text="London is the capital of UK.", score=0.8),
        RetrievedChunk(doc_id="doc2", text="France is a country in Europe.", score=0.7),
        RetrievedChunk(doc_id="doc5", text="Berlin is the capital of Germany.", score=0.6),
        RetrievedChunk(doc_id="doc3", text="Paris has a population of 2M.", score=0.5),
    ]

    eval_result = EvalResult(
        evaluation_id="eval-1",
        run_id="run-1",
        test_case_id="test-1",
        retrieved_context=retrieved_context,
        generated_answer="Paris is the capital of France.",
    )

    # Create EvaluationCase (new path)
    evaluation_case = EvaluationCase(
        id="test-1",
        question="What is the capital of France?",
        contexts=[
            "Paris is the capital of France.",
            "London is the capital of UK.",
            "France is a country in Europe.",
            "Berlin is the capital of Germany.",
            "Paris has a population of 2M.",
        ],
        answer="Paris is the capital of France.",
        reference="Paris",
        metadata={
            "dataset_name": "test_dataset",
            "expected_doc_ids": ["doc1", "doc2", "doc3"],
            "retrieved_doc_ids": ["doc1", "doc4", "doc2", "doc5", "doc3"],
            "retrieved_scores": [0.9, 0.8, 0.7, 0.6, 0.5],
        },
    )

    return test_case, eval_result, evaluation_case


def test_retrieval_metrics_old_vs_new_path():
    """Test that 4 legacy retrieval metrics produce identical scores
    whether called via old TestCase/EvalResult path or new EvaluationCase path."""

    test_case, eval_result, evaluation_case = make_test_data()

    # The 4 legacy retrieval metrics to test (6 variants with different k values)
    metrics_old = [
        PrecisionAtK(k=3),
        PrecisionAtK(k=5),
        RecallAtK(k=3),
        RecallAtK(k=5),
        MRR(),
        NDCG(k=5),
    ]

    # Get metrics via new registry (which uses legacy adapter for these)
    from rag_score.core.metric import get_metric

    metrics_new = [
        get_metric("precision_at_3"),
        get_metric("precision_at_5"),
        get_metric("recall_at_3"),
        get_metric("recall_at_5"),
        get_metric("mrr"),
        get_metric("ndcg_at_5"),
    ]

    # Test each metric pair
    for old_metric, new_metric in zip(metrics_old, metrics_new):
        # Old path: call score() with TestCase and EvalResult
        import asyncio
        old_score = asyncio.run(old_metric.score(test_case, eval_result))

        # New path: call evaluate() with EvaluationCase
        new_result = new_metric.evaluate(evaluation_case)
        new_score = new_result.score_value

        # Scores should be identical (or very close due to floating point)
        assert abs(old_score - new_score) < 1e-10, (
            f"Score mismatch for {old_metric.name}: "
            f"old={old_score}, new={new_score}"
        )

    print("All 6 legacy retrieval metric variants produce identical scores!")


def test_retrieval_metrics_edge_cases():
    """Test edge cases: no expected doc_ids, empty retrieved context, etc."""

    # Case 1: No expected doc_ids
    test_case_no_expected = TestCase(
        test_case_id="test-2",
        dataset_name="test",
        question="Q?",
        expected_doc_ids=[],
        metadata={},
    )
    eval_result_no_expected = EvalResult(
        evaluation_id="eval-2",
        run_id="run-1",
        test_case_id="test-2",
        retrieved_context=[],
        generated_answer="A",
    )
    eval_case_no_expected = EvaluationCase(
        id="test-2",
        question="Q?",
        contexts=[],
        answer="A",
        metadata={"expected_doc_ids": [], "retrieved_doc_ids": []},
    )

    metrics_old = [PrecisionAtK(k=5), RecallAtK(k=5), MRR(), NDCG(k=5)]
    from rag_score.core.metric import get_metric
    metrics_new = [get_metric("precision_at_5"), get_metric("recall_at_5"), get_metric("mrr"), get_metric("ndcg_at_5")]

    for old_metric, new_metric in zip(metrics_old, metrics_new):
        import asyncio
        old_score = asyncio.run(old_metric.score(test_case_no_expected, eval_result_no_expected))
        new_result = new_metric.evaluate(eval_case_no_expected)
        new_score = new_result.score_value
        assert abs(old_score - new_score) < 1e-10, f"Mismatch for {old_metric.name} with no expected: old={old_score}, new={new_score}"

    # Case 2: Retrieved doc_ids but no matches
    test_case_no_match = TestCase(
        test_case_id="test-3",
        dataset_name="test",
        question="Q?",
        expected_doc_ids=["doc1", "doc2"],
        metadata={},
    )
    eval_result_no_match = EvalResult(
        evaluation_id="eval-3",
        run_id="run-1",
        test_case_id="test-3",
        retrieved_context=[
            RetrievedChunk(doc_id="doc3", text="irrelevant", score=0.5),
            RetrievedChunk(doc_id="doc4", text="also irrelevant", score=0.4),
        ],
        generated_answer="A",
    )
    eval_case_no_match = EvaluationCase(
        id="test-3",
        question="Q?",
        contexts=["irrelevant", "also irrelevant"],
        answer="A",
        metadata={
            "expected_doc_ids": ["doc1", "doc2"],
            "retrieved_doc_ids": ["doc3", "doc4"],
            "retrieved_scores": [0.5, 0.4],
        },
    )

    for old_metric, new_metric in zip(metrics_old, metrics_new):
        import asyncio
        old_score = asyncio.run(old_metric.score(test_case_no_match, eval_result_no_match))
        new_result = new_metric.evaluate(eval_case_no_match)
        new_score = new_result.score_value
        assert abs(old_score - new_score) < 1e-10, f"Mismatch for {old_metric.name} with no match: old={old_score}, new={new_score}"

    print("All edge cases pass for 4 legacy metrics!")


if __name__ == "__main__":
    test_retrieval_metrics_old_vs_new_path()
    test_retrieval_metrics_edge_cases()
    print("All tests passed!")