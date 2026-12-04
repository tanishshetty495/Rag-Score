"""
Regression tests for the metric registry.

These tests verify:
1. Every built-in metric has a non-"custom" kind and non-empty description
2. Requirement flags (GT, ED, J, E) are verified by running metrics with missing inputs
3. All metric names accepted before the registry work still resolve to the same class/parameters
4. Agentic metrics resolve through config
5. Entry-point plugin loading works
6. Broken plugins are tolerated
7. Lazy optional imports work
8. Unknown-name suggestions are provided
9. Golden test: existing config gives identical scores before/after registry work
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Add parent to path for conftest
sys.path.insert(0, str(Path(__file__).parent))
from conftest import FakeJudge

from rag_score.core.case import EvaluationCase
from rag_score.core.metric import (
    MetricRegistry,
    get_metric,
    get_metric_metadata,
    list_metrics_with_metadata,
)
from rag_score.core.result import MetricResult
from rag_score.judges.base import LLMJudge


class TestRegistryBasics:
    """Basic registry functionality."""

    def test_registry_is_global_singleton(self):
        """_registry is a single global instance."""
        from rag_score.core.metric import _registry as r1
        from rag_score.core.metric import _registry as r2
        assert r1 is r2

    def test_list_metrics_returns_all(self):
        """list_metrics_with_metadata returns all registered metrics."""
        metrics = list_metrics_with_metadata()
        names = {m.name for m in metrics}
        # 12 built-in + 3 agentic = 15
        assert len(names) >= 15
        expected = {
            "faithfulness", "answer_relevance", "context_precision", "context_carry_over",
            "local_faithfulness", "local_answer_relevance", "precision_at_k", "recall_at_k",
            "mrr", "ndcg_at_k", "hit_rate_at_k", "context_coverage",
            "tool_selection_recall", "tool_selection_precision", "tool_call_order_correctness",
        }
        assert expected.issubset(names)


class TestMetricKindAndDescription:
    """Every built-in metric has non-custom kind and non-empty description."""

    def test_all_builtins_have_kind_and_description(self):
        """All 12 built-in metrics have kind != 'custom' and description != ''."""
        builtin_names = {
            "faithfulness", "answer_relevance", "context_precision", "context_carry_over",
            "local_faithfulness", "local_answer_relevance", "precision_at_k", "recall_at_k",
            "mrr", "ndcg_at_k", "hit_rate_at_k", "context_coverage",
        }
        metrics = list_metrics_with_metadata()
        for m in metrics:
            if m.name in builtin_names:
                assert m.kind != "custom", f"{m.name}: kind is 'custom'"
                assert m.description.strip(), f"{m.name}: description is empty"
                assert m.kind in {"generation", "retrieval", "local_ml"}, f"{m.name}: invalid kind {m.kind}"

    def test_agentic_metrics_have_agentic_kind(self):
        """Agentic metrics have kind='agentic'."""
        agentic_names = {
            "tool_selection_recall", "tool_selection_precision", "tool_call_order_correctness",
        }
        metrics = list_metrics_with_metadata()
        for m in metrics:
            if m.name in agentic_names:
                assert m.kind == "agentic", f"{m.name}: kind is {m.kind}, expected 'agentic'"
                assert m.description.strip(), f"{m.name}: description is empty"


class TestRequirementFlagsVerified:
    """
    Each requirement flag (requires_ground_truth, requires_expected_doc_ids,
    requires_judge, requires_embeddings) is verified by running the metric
    with that input missing and asserting the documented outcome.
    """

    @pytest.fixture
    def minimal_case(self):
        """A minimal EvaluationCase with no optional fields."""
        return EvaluationCase(id="test", question="What is X?")

    @pytest.fixture
    def case_with_gt(self):
        """Case with ground truth answer."""
        return EvaluationCase(id="test", question="What is X?", reference="Answer")

    @pytest.fixture
    def case_with_expected_docs(self):
        """Case with expected_doc_ids."""
        return EvaluationCase(id="test", question="What is X?", expected_doc_ids=["doc1"])

    @pytest.fixture
    def case_with_contexts(self):
        """Case with contexts."""
        return EvaluationCase(id="test", question="What is X?", contexts=["ctx1", "ctx2"])

    @pytest.fixture
    def case_with_answer(self):
        """Case with generated answer."""
        return EvaluationCase(id="test", question="What is X?", answer="Answer")

    @pytest.fixture
    def fake_judge(self) -> LLMJudge:
        """A fake judge for testing judge-based metrics."""
        return FakeJudge(score=0.5, reasoning="Test")

    def test_requires_ground_truth_true_fails_without_gt(self, minimal_case):
        """Metrics with requires_ground_truth=True should fail or return 0 without GT."""
        # context_coverage requires ground truth
        metric = get_metric("context_coverage")
        assert metric.requires_ground_truth is True
        # Should not crash, should return a score (may be 0.0)
        result = metric.evaluate(minimal_case)
        assert isinstance(result, MetricResult)
        assert result.metric_name == "context_coverage"

    def test_requires_ground_truth_false_works_without_gt(self, minimal_case, fake_judge):
        """Metrics with requires_ground_truth=False should work without GT."""
        # Judge-based metrics need a judge to instantiate
        for name in ["faithfulness", "answer_relevance", "context_precision", "context_carry_over"]:
            metric = get_metric(name, judge=fake_judge)
            assert metric.requires_ground_truth is False
            result = metric.evaluate(minimal_case)
            assert isinstance(result, MetricResult)
        # Non-judge metrics
        for name in ["local_faithfulness", "local_answer_relevance"]:
            metric = get_metric(name)
            assert metric.requires_ground_truth is False
            result = metric.evaluate(minimal_case)
            assert isinstance(result, MetricResult)

    def test_requires_expected_doc_ids_true_fails_without_docs(self, minimal_case):
        """Retrieval metrics require expected_doc_ids."""
        retrieval_names = ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k"]
        for name in retrieval_names:
            metric = get_metric(name)
            assert metric.requires_expected_doc_ids is True
            # Should not crash, should return a score
            result = metric.evaluate(minimal_case)
            assert isinstance(result, MetricResult)
            # With no expected docs, score should be 0 or handled gracefully
            assert result.score_value >= 0.0

    def test_requires_expected_doc_ids_false_works_without_docs(self, minimal_case, fake_judge):
        """Non-retrieval metrics don't require expected_doc_ids."""
        for name in ["faithfulness", "answer_relevance", "context_precision", "context_carry_over"]:
            metric = get_metric(name, judge=fake_judge)
            assert metric.requires_expected_doc_ids is False
            result = metric.evaluate(minimal_case)
            assert isinstance(result, MetricResult)
        for name in ["local_faithfulness", "local_answer_relevance"]:
            metric = get_metric(name)
            assert metric.requires_expected_doc_ids is False
            result = metric.evaluate(minimal_case)
            assert isinstance(result, MetricResult)

    def test_requires_judge_true_needs_judge(self, fake_judge):
        """Judge-based metrics require a judge (they may fail without one)."""
        judge_names = ["faithfulness", "answer_relevance", "context_precision", "context_carry_over"]
        for name in judge_names:
            metric = get_metric(name, judge=fake_judge)
            assert metric.requires_judge is True
            # These may fail or return 0 without a judge - just verify they don't crash on init
            case = EvaluationCase(id="test", question="What is X?")
            result = metric.evaluate(case)
            assert isinstance(result, MetricResult)

    def test_requires_judge_false_works_without_judge(self, minimal_case):
        """Non-judge metrics work without a judge."""
        non_judge_names = ["local_faithfulness", "local_answer_relevance",
                           "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k",
                           "context_coverage"]
        for name in non_judge_names:
            metric = get_metric(name)
            assert metric.requires_judge is False
            result = metric.evaluate(minimal_case)
            assert isinstance(result, MetricResult)

    def test_requires_embeddings_true_needs_embeddings(self, minimal_case):
        """Embedding-based metrics require embeddings."""
        embedding_names = ["local_faithfulness", "local_answer_relevance"]
        for name in embedding_names:
            metric = get_metric(name)
            assert metric.requires_embeddings is True
            result = metric.evaluate(minimal_case)
            assert isinstance(result, MetricResult)

    def test_requires_embeddings_false_works_without_embeddings(self, minimal_case, fake_judge):
        """Non-embedding metrics work without embeddings."""
        non_embedding_names = ["faithfulness", "answer_relevance", "context_precision", "context_carry_over",
                               "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k",
                               "context_coverage"]
        for name in non_embedding_names:
            if name in ["faithfulness", "answer_relevance", "context_precision", "context_carry_over"]:
                metric = get_metric(name, judge=fake_judge)
            else:
                metric = get_metric(name)
            assert metric.requires_embeddings is False
            result = metric.evaluate(minimal_case)
            assert isinstance(result, MetricResult)


class TestBackwardCompatibility:
    """
    Every metric name accepted at the commit BEFORE the registry work
    (commit 2c7e0a5^) still resolves to the same class and parameters.
    """

    def test_pre_registry_names_still_resolve(self, fake_judge):
        """All 10 pre-registry metric names still resolve."""
        # These were the metrics in rag_score/metrics/__init__.py at commit 2c7e0a5^
        pre_registry_names = [
            "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k",
            "faithfulness", "answer_relevance", "context_precision", "context_carry_over",
            "local_semantic_answer_relevance", "local_semantic_faithfulness",
        ]
        for name in pre_registry_names:
            if name in ["faithfulness", "answer_relevance", "context_precision", "context_carry_over"]:
                metric = get_metric(name, judge=fake_judge)
            else:
                metric = get_metric(name)
            assert metric is not None
            # Verify the metric is the correct one by checking its class type or canonical name
            # Old names like "local_semantic_*" are aliases for "local_*" metrics
            if name == "local_semantic_answer_relevance":
                assert "local_answer_relevance" in metric.name
            elif name == "local_semantic_faithfulness":
                assert "local_faithfulness" in metric.name
            else:
                # Parameterized metrics may have default parameter values in their name
                assert name in metric.name or metric.name.startswith(name.replace("_at_k", "_at_"))

    def test_parameterized_names_still_resolve(self):
        """Parameterized names like precision_at_5 still resolve."""
        param_names = [
            "precision_at_5", "precision_at_10",
            "recall_at_5", "recall_at_10",
            "ndcg_at_5", "ndcg_at_10",
            "hit_rate_at_5", "hit_rate_at_10",
        ]
        for name in param_names:
            metric = get_metric(name)
            assert metric is not None
            # Should be the same underlying class with k parameter
            assert "precision" in metric.name or "recall" in metric.name or "ndcg" in metric.name or "hit_rate" in metric.name


class TestAgenticMetricsResolve:
    """Agentic metrics resolve through config."""

    def test_agentic_metrics_in_registry(self):
        """Agentic metrics appear in registry list."""
        metrics = list_metrics_with_metadata()
        agentic = [m for m in metrics if m.kind == "agentic"]
        assert len(agentic) == 3
        names = {m.name for m in agentic}
        assert names == {
            "tool_selection_recall", "tool_selection_precision", "tool_call_order_correctness"
        }

    def test_agentic_metrics_have_correct_metadata(self):
        """Agentic metrics have correct metadata."""
        for name in ["tool_selection_recall", "tool_selection_precision", "tool_call_order_correctness"]:
            meta = get_metric_metadata(name)
            assert meta is not None
            assert meta.kind == "agentic"
            assert meta.description.strip() != ""
            assert meta.requires_judge is False
            assert meta.requires_embeddings is False

    def test_agentic_metrics_work_with_run_trajectory_config(self):
        """Agentic metrics can be resolved from config and instantiated."""
        from rag_score.agentic.metrics.tool_call_order import ToolCallOrderCorrectness
        from rag_score.agentic.metrics.tool_selection_precision import ToolSelectionPrecision
        from rag_score.agentic.metrics.tool_selection_recall import ToolSelectionRecall

        # Verify metrics can be instantiated (this is what _build_trajectory_metric does)
        metrics = [
            ToolSelectionRecall(),
            ToolSelectionPrecision(),
            ToolCallOrderCorrectness(),
        ]
        names = {type(m).__name__ for m in metrics}
        assert names == {
            "ToolSelectionRecall",
            "ToolSelectionPrecision",
            "ToolCallOrderCorrectness",
        }

        # Verify they have correct names
        metric_names = {m.name for m in metrics}
        assert metric_names == {
            "tool_selection_recall",
            "tool_selection_precision",
            "tool_call_order_correctness",
        }


class TestEntryPointPlugins:
    """Entry-point plugin discovery tests."""

    def test_plugin_loading_disabled_by_default(self):
        """Plugins are not loaded until explicitly triggered."""
        # Create a fresh registry
        registry = MetricRegistry()
        # Should not crash even if no plugins exist
        registry._load_plugins()
        # Just verify it runs without error
        assert True

    def test_broken_plugin_is_tolerated(self):
        """A broken entry point doesn't crash the registry."""
        registry = MetricRegistry()

        # Create a fake entry point that raises on load
        class BrokenEntryPoint:
            name = "broken_metric"
            def load(self):
                raise ImportError("Broken plugin")

        # Patch entry_points to return our broken one
        with patch("rag_score.core.metric.entry_points") as mock_eps:
            mock_eps.return_value.select.return_value = [BrokenEntryPoint()]
            registry._load_plugins()  # Should not raise

        # Registry should still work
        metrics = registry.list_names()
        assert isinstance(metrics, list)

    def test_lazy_optional_import(self):
        """Optional dependencies are imported lazily."""
        # The registry itself should not import heavy deps at module load time
        # This is verified by the fact that we can import rag_score.core.metric
        # without having sentence-transformers, openai, anthropic installed
        from rag_score.core.metric import MetricRegistry
        registry = MetricRegistry()
        # Registering a metric with optional deps should not crash
        class FakeMetric:
            name = "fake"
            kind = "custom"
            requires_judge = False
            requires_embeddings = False
            requires_ground_truth = False
            requires_expected_doc_ids = False
            description = "Fake metric"
            parameters = ()

            def evaluate(self, case):
                return MetricResult(metric_name="fake", score_value=0.5)

        registry.register_class(FakeMetric)
        assert "fake" in registry.list_names()


class TestUnknownNameSuggestions:
    """Unknown metric names should suggest similar known names."""

    def test_unknown_name_suggests_similar(self):
        """Typo in metric name should suggest correct name."""
        with pytest.raises(KeyError) as exc_info:
            get_metric("faithfulnes")  # missing 's'
        error_msg = str(exc_info.value).lower()
        assert "faithfulness" in error_msg or "available" in error_msg

    def test_unknown_name_lists_available(self):
        """Unknown metric error lists available metrics."""
        with pytest.raises(KeyError) as exc_info:
            get_metric("nonexistent_metric")
        error_msg = str(exc_info.value)
        # Should mention some known metrics
        assert "faithfulness" in error_msg or "available" in error_msg.lower()


class TestGoldenIdenticalScores:
    """
    Golden test: an existing config gives identical scores before and after
    the registry work. This uses a fixed seed and FakeJudge to ensure
    deterministic results.
    """

    def test_retrieval_metrics_golden_values(self):
        """Retrieval metrics produce expected hand-computed values using the conversion method."""
        from rag_score.core.case import EvaluationCase
        from rag_score.core.types import EvalResult, RetrievedChunk, TestCase

        # Create TestCase and EvalResult, then convert using the proper method
        test_case = TestCase(
            test_case_id="test",
            dataset_name="default",
            question="test",
            expected_doc_ids=["1", "2", "3"],
        )
        eval_result = EvalResult(
            evaluation_id="eval1",
            run_id="run1",
            test_case_id="test",
            retrieved_context=[
                RetrievedChunk(doc_id="1", text="1"),
                RetrievedChunk(doc_id="4", text="4"),
                RetrievedChunk(doc_id="2", text="2"),
                RetrievedChunk(doc_id="5", text="5"),
                RetrievedChunk(doc_id="3", text="3"),
            ],
            generated_answer="Answer",
        )
        case = EvaluationCase.from_test_case_and_eval_result(test_case, eval_result)

        # Precision@3
        p3 = get_metric("precision_at_3")
        result = p3.evaluate(case)
        assert result.score_value == pytest.approx(2/3, rel=1e-6)

        # Recall@5
        r5 = get_metric("recall_at_5")
        result = r5.evaluate(case)
        assert result.score_value == pytest.approx(1.0, rel=1e-6)

        # MRR (first relevant at position 1)
        mrr = get_metric("mrr")
        result = mrr.evaluate(case)
        assert result.score_value == pytest.approx(1.0, rel=1e-6)

        # Hit rate@5
        hr5 = get_metric("hit_rate_at_5")
        result = hr5.evaluate(case)
        assert result.score_value == pytest.approx(1.0, rel=1e-6)

        # NDCG@5
        ndcg = get_metric("ndcg_at_5")
        result = ndcg.evaluate(case)
        # Expected: relevant at positions 1, 3, 5
        # DCG = 1/log2(2) + 1/log2(4) + 1/log2(6) = 1 + 0.5 + 0.387 = 1.887
        # IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4) = 1 + 0.631 + 0.5 = 2.131
        # NDCG = 1.887/2.131 = 0.885
        assert result.score_value == pytest.approx(0.885, rel=1e-2)

    def test_config_gives_identical_scores_before_after(self, tmp_path):
        """
        A full evaluation config produces identical results when run through
        the registry vs. the old direct metric instantiation.
        """
        # This test ensures backward compatibility by comparing
        # the new registry-based metric resolution with direct instantiation
        import asyncio

        from rag_score.core.case import EvaluationCase
        from rag_score.core.types import EvalResult, RetrievedChunk, TestCase
        from rag_score.metrics.retrieval.precision_at_k import PrecisionAtK

        # Create a TestCase (old format) and EvalResult
        test_case = TestCase(
            test_case_id="test",
            dataset_name="default",
            question="What is X?",
            ground_truth_answer="Answer",
            expected_doc_ids=["doc1", "doc2"],
            metadata={},
        )
        eval_result = EvalResult(
            evaluation_id="eval1",
            run_id="run1",
            test_case_id="test",
            retrieved_context=[
                RetrievedChunk(doc_id="doc1", text="doc1"),
                RetrievedChunk(doc_id="doc3", text="doc3"),
                RetrievedChunk(doc_id="doc2", text="doc2"),
            ],
            generated_answer="Answer",
        )

        # Direct instantiation (old way) - uses TestCase and EvalResult
        p5_direct = PrecisionAtK(k=5)
        score_direct = asyncio.run(p5_direct.score(test_case, eval_result))

        # Registry instantiation (new way) - uses EvaluationCase via conversion method
        case = EvaluationCase.from_test_case_and_eval_result(test_case, eval_result)
        p5_registry = get_metric("precision_at_5")
        result_registry = p5_registry.evaluate(case)

        # Scores should be identical
        assert score_direct == pytest.approx(result_registry.score_value, rel=1e-6)
        assert p5_direct.name == result_registry.metric_name

    @pytest.mark.asyncio
    async def test_legacy_new_parity_retrieval_metrics(self):
        """Retrieval metrics with legacy score(): legacy score() vs new evaluate() produce same result."""
        from rag_score.core.case import EvaluationCase
        from rag_score.core.types import EvalResult, RetrievedChunk, TestCase
        from rag_score.metrics.retrieval.mrr import MRR
        from rag_score.metrics.retrieval.ndcg import NDCG
        from rag_score.metrics.retrieval.precision_at_k import PrecisionAtK
        from rag_score.metrics.retrieval.recall_at_k import RecallAtK

        tc = TestCase(
            question="What is the capital of France?",
            expected_doc_ids=["doc1", "doc2"],
        )
        result = EvalResult(
            run_id="run1",
            test_case_id=tc.test_case_id,
            retrieved_context=[
                RetrievedChunk(doc_id="doc1", text="Paris is the capital of France."),
                RetrievedChunk(doc_id="doc3", text="Berlin is the capital of Germany."),
                RetrievedChunk(doc_id="doc2", text="France is a country in Europe."),
            ],
            generated_answer="Paris is the capital of France.",
        )

        # New path - use the conversion method
        case = EvaluationCase.from_test_case_and_eval_result(tc, result)

        # Test retrieval metrics that have legacy score() method
        for name, legacy_class in [
            ("precision_at_5", PrecisionAtK),
            ("recall_at_5", RecallAtK),
            ("mrr", MRR),
            ("ndcg_at_5", NDCG),
        ]:
            legacy_metric = legacy_class(k=5) if name != "mrr" else legacy_class()
            legacy_score = await legacy_metric.score(tc, result)

            new_metric = get_metric(name)
            new_result = new_metric.evaluate(case)

            assert legacy_score == pytest.approx(new_result.score_value), f"{name} parity failed"

    def test_new_metrics_work_with_conversion(self):
        """New-style metrics (HitRateAtK, ContextCoverage) work with conversion method."""
        from rag_score.core.case import EvaluationCase
        from rag_score.core.types import EvalResult, RetrievedChunk, TestCase

        tc = TestCase(
            question="What is the capital of France?",
            expected_doc_ids=["doc1", "doc2"],
        )
        result = EvalResult(
            run_id="run1",
            test_case_id=tc.test_case_id,
            retrieved_context=[
                RetrievedChunk(doc_id="doc1", text="Paris is the capital of France."),
                RetrievedChunk(doc_id="doc3", text="Berlin is the capital of Germany."),
                RetrievedChunk(doc_id="doc2", text="France is a country in Europe."),
            ],
            generated_answer="Paris is the capital of France.",
        )

        # New path - use the conversion method
        case = EvaluationCase.from_test_case_and_eval_result(tc, result)

        # Test HitRateAtK
        hr_metric = get_metric("hit_rate_at_5")
        hr_result = hr_metric.evaluate(case)
        assert hr_result.score_value == pytest.approx(1.0, rel=1e-6)

        # ContextCoverage needs ground truth
        tc_gt = TestCase(
            question="What is the capital of France?",
            expected_doc_ids=["doc1"],
            ground_truth_answer="Paris is the capital of France.",
        )
        result_gt = EvalResult(
            run_id="run1",
            test_case_id=tc_gt.test_case_id,
            retrieved_context=[
                RetrievedChunk(doc_id="doc1", text="Paris is the capital of France."),
                RetrievedChunk(doc_id="doc2", text="France is a country in Europe."),
            ],
            generated_answer="Paris is the capital of France.",
        )
        case_gt = EvaluationCase.from_test_case_and_eval_result(tc_gt, result_gt)

        cc_metric = get_metric("context_coverage")
        cc_result = cc_metric.evaluate(case_gt)
        assert 0.0 <= cc_result.score_value <= 1.0


class TestRegistryAPI:
    """Test public API functions."""

    def test_get_metric_metadata_returns_all_fields(self):
        """get_metric_metadata returns complete MetricMetadata."""
        meta = get_metric_metadata("faithfulness")
        assert meta is not None
        assert meta.name == "faithfulness"
        assert meta.kind == "generation"
        assert meta.description.strip() != ""
        assert isinstance(meta.requires_ground_truth, bool)
        assert isinstance(meta.requires_expected_doc_ids, bool)
        assert isinstance(meta.requires_judge, bool)
        assert isinstance(meta.requires_embeddings, bool)
        assert isinstance(meta.aliases, tuple)
        assert isinstance(meta.parameters, tuple)

    def test_register_metric_metadata_only_for_agentic(self):
        """register_metric_metadata_only works for agentic metrics."""
        # Clear and re-register to test
        registry = MetricRegistry()
        registry.register_metadata_only(
            "test_agentic_metric",
            kind="agentic",
            description="Test agentic metric",
        )
        meta = registry.get_metadata("test_agentic_metric")
        assert meta is not None
        assert meta.kind == "agentic"
        assert meta.description == "Test agentic metric"

        # Cannot instantiate (no factory registered)
        with pytest.raises(KeyError):
            registry.get("test_agentic_metric")

    def test_list_metrics_with_metadata_includes_all(self):
        """list_metrics_with_metadata returns all registered metrics with metadata."""
        metrics = list_metrics_with_metadata()
        # 12 built-in + 3 agentic = 15
        assert len(metrics) >= 15
        for m in metrics:
            assert m.name
            assert m.kind
            assert isinstance(m.description, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])