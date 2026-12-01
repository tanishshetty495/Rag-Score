"""
Regression/golden tests for generation metrics using FakeJudge (no network/API keys).
"""

from __future__ import annotations

# Import the FakeJudge from conftest
import sys
from pathlib import Path

import pytest

from rag_score.core.types import EvalResult, RetrievedChunk, TestCase
from rag_score.metrics.generation.answer_relevance import AnswerRelevance
from rag_score.metrics.generation.context_carry_over import ContextCarryOver
from rag_score.metrics.generation.context_precision import ContextPrecision
from rag_score.metrics.generation.faithfulness import Faithfulness
from rag_score.metrics.generation.local_answer_relevance import LocalSemanticAnswerRelevance
from rag_score.metrics.generation.local_faithfulness import LocalSemanticFaithfulness

sys.path.insert(0, str(Path(__file__).parent))
from conftest import FakeJudge


class TestFaithfulnessRegression:
    """Golden tests for Faithfulness metric."""

    @pytest.mark.asyncio
    async def test_faithfulness_returns_judge_score(self):
        """Faithfulness returns the judge's score."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer="Paris is the capital of France.",
        )
        judge = FakeJudge(score=0.8, reasoning="Fully supported.")
        metric = Faithfulness(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.8

    @pytest.mark.asyncio
    async def test_faithfulness_score_with_reasoning(self):
        """score_with_reasoning returns both score and reasoning."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer="Paris is the capital of France.",
        )
        judge = FakeJudge(score=0.8, reasoning="Fully supported.")
        metric = Faithfulness(judge=judge)
        score, reasoning = await metric.score_with_reasoning(tc, result)
        assert score == 0.8
        assert reasoning == "Fully supported."

    @pytest.mark.asyncio
    async def test_faithfulness_no_answer_skips_judge(self):
        """No generated answer -> 0.0, no judge call."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer=None,
        )
        judge = FakeJudge(score=0.8)
        metric = Faithfulness(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    @pytest.mark.asyncio
    async def test_faithfulness_no_context_skips_judge(self):
        """No retrieved context -> 0.0, no judge call."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[],
            generated_answer="Paris",
        )
        judge = FakeJudge(score=0.8)
        metric = Faithfulness(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    @pytest.mark.asyncio
    async def test_faithfulness_empty_answer_skips_judge(self):
        """Empty string answer -> 0.0, no judge call."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer="",
        )
        judge = FakeJudge(score=0.8)
        metric = Faithfulness(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    def test_faithfulness_requires_api_key(self):
        """Faithfulness requires_api_key is True."""
        judge = FakeJudge()
        assert Faithfulness(judge=judge).requires_api_key is True


class TestAnswerRelevanceRegression:
    """Golden tests for AnswerRelevance metric."""

    @pytest.mark.asyncio
    async def test_answer_relevance_returns_judge_score(self):
        """AnswerRelevance returns the judge's score."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer="Paris is the capital of France.",
        )
        judge = FakeJudge(score=0.9, reasoning="Directly answers the question.")
        metric = AnswerRelevance(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.9

    @pytest.mark.asyncio
    async def test_answer_relevance_no_answer_skips_judge(self):
        """No generated answer -> 0.0, no judge call."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer=None,
        )
        judge = FakeJudge(score=0.9)
        metric = AnswerRelevance(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    @pytest.mark.asyncio
    async def test_answer_relevance_does_not_require_context(self):
        """AnswerRelevance works without context (question + answer only)."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[],
            generated_answer="Paris is the capital of France.",
        )
        judge = FakeJudge(score=0.9)
        metric = AnswerRelevance(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.9
        assert judge.call_count == 1

    def test_answer_relevance_requires_api_key(self):
        """AnswerRelevance requires_api_key is True."""
        judge = FakeJudge()
        assert AnswerRelevance(judge=judge).requires_api_key is True


class TestContextPrecisionRegression:
    """Golden tests for ContextPrecision metric."""

    @pytest.mark.asyncio
    async def test_context_precision_returns_judge_score(self):
        """ContextPrecision returns the judge's score."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer="Paris",
        )
        judge = FakeJudge(score=0.7, reasoning="Context is relevant.")
        metric = ContextPrecision(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.7

    @pytest.mark.asyncio
    async def test_context_precision_no_context_skips_judge(self):
        """No retrieved context -> 0.0, no judge call."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[],
            generated_answer="Paris",
        )
        judge = FakeJudge(score=0.7)
        metric = ContextPrecision(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    @pytest.mark.asyncio
    async def test_context_precision_does_not_require_answer(self):
        """ContextPrecision works without generated answer."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer=None,
        )
        judge = FakeJudge(score=0.7)
        metric = ContextPrecision(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.7
        assert judge.call_count == 1

    def test_context_precision_requires_api_key(self):
        """ContextPrecision requires_api_key is True."""
        judge = FakeJudge()
        assert ContextPrecision(judge=judge).requires_api_key is True


class TestContextCarryOverRegression:
    """Golden tests for ContextCarryOver metric."""

    @pytest.mark.asyncio
    async def test_context_carry_over_with_history_scores_from_judge(self):
        """With valid history, calls judge and returns score."""
        tc = TestCase(
            question="What about the second one?",
            metadata={"conversation_history": [{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": "Paris is the capital of France."}]},
        )
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Berlin is the capital of Germany.")],
            generated_answer="The second one is Berlin.",
        )
        judge = FakeJudge(score=0.8, reasoning="Correctly resolves 'the second one' to Berlin.")
        metric = ContextCarryOver(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.8

    @pytest.mark.asyncio
    async def test_context_carry_over_without_history_returns_zero(self):
        """Missing history -> 0.0, no judge call."""
        tc = TestCase(question="What about the second one?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Berlin")],
            generated_answer="Berlin",
        )
        judge = FakeJudge(score=0.8)
        metric = ContextCarryOver(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    @pytest.mark.asyncio
    async def test_context_carry_over_with_empty_history_returns_zero(self):
        """Empty history list -> 0.0, no judge call."""
        tc = TestCase(question="What about the second one?", metadata={"conversation_history": []})
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Berlin")],
            generated_answer="Berlin",
        )
        judge = FakeJudge(score=0.8)
        metric = ContextCarryOver(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    @pytest.mark.asyncio
    async def test_context_carry_over_malformed_history_returns_zero(self):
        """Malformed history entries -> 0.0, no judge call."""
        tc = TestCase(
            question="What about the second one?",
            metadata={"conversation_history": [{"role": "user"}]},  # missing content
        )
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Berlin")],
            generated_answer="Berlin",
        )
        judge = FakeJudge(score=0.8)
        metric = ContextCarryOver(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    @pytest.mark.asyncio
    async def test_context_carry_over_no_answer_returns_zero(self):
        """No generated answer -> 0.0, no judge call."""
        tc = TestCase(
            question="What about the second one?",
            metadata={"conversation_history": [{"role": "user", "content": "What is the capital of France?"}]},
        )
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Berlin")],
            generated_answer=None,
        )
        judge = FakeJudge(score=0.8)
        metric = ContextCarryOver(judge=judge)
        score = await metric.score(tc, result)
        assert score == 0.0
        assert judge.call_count == 0

    def test_context_carry_over_requires_api_key(self):
        """ContextCarryOver requires_api_key is True."""
        judge = FakeJudge()
        assert ContextCarryOver(judge=judge).requires_api_key is True


class TestLocalSemanticFaithfulnessRegression:
    """Golden tests for LocalSemanticFaithfulness metric."""

    @pytest.mark.asyncio
    async def test_local_faithfulness_similar_scores_high(self):
        """Similar answer and context -> high score."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer="The capital of France is Paris.",
        )
        metric = LocalSemanticFaithfulness()
        score = await metric.score(tc, result)
        assert score > 0.8  # Should be high for semantically similar text

    @pytest.mark.asyncio
    async def test_local_faithfulness_dissimilar_scores_low(self):
        """Dissimilar answer and context -> low score."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Berlin is the capital of Germany.")],
            generated_answer="Paris is the capital of France.",
        )
        metric = LocalSemanticFaithfulness()
        score = await metric.score(tc, result)
        assert score < 0.5  # Should be low for dissimilar text

    @pytest.mark.asyncio
    async def test_local_faithfulness_no_answer_returns_zero(self):
        """No answer -> 0.0 without calling encoder."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer=None,
        )
        metric = LocalSemanticFaithfulness()
        score = await metric.score(tc, result)
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_local_faithfulness_no_context_returns_zero(self):
        """No context -> 0.0 without calling encoder."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[],
            generated_answer="Paris is the capital of France.",
        )
        metric = LocalSemanticFaithfulness()
        score = await metric.score(tc, result)
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_local_faithfulness_multiple_context_chunks_joined(self):
        """Multiple context chunks are joined for comparison."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[
                RetrievedChunk(doc_id="d1", text="Paris is the capital"),
                RetrievedChunk(doc_id="d2", text="of France."),
            ],
            generated_answer="Paris is the capital of France.",
        )
        metric = LocalSemanticFaithfulness()
        score = await metric.score(tc, result)
        assert score > 0.8

    def test_local_faithfulness_requires_no_api_key(self):
        """LocalSemanticFaithfulness requires_api_key is False."""
        assert LocalSemanticFaithfulness().requires_api_key is False


class TestLocalSemanticAnswerRelevanceRegression:
    """Golden tests for LocalSemanticAnswerRelevance metric."""

    @pytest.mark.asyncio
    async def test_local_answer_relevance_relevant_scores_high(self):
        """Relevant answer -> high score."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer="The capital of France is Paris.",
        )
        metric = LocalSemanticAnswerRelevance()
        score = await metric.score(tc, result)
        assert score > 0.8

    @pytest.mark.asyncio
    async def test_local_answer_relevance_no_answer_returns_zero(self):
        """No answer -> 0.0 without calling encoder."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="Paris is the capital of France.")],
            generated_answer=None,
        )
        metric = LocalSemanticAnswerRelevance()
        score = await metric.score(tc, result)
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_local_answer_relevance_does_not_require_context(self):
        """Works without context (question + answer only)."""
        tc = TestCase(question="What is the capital of France?")
        result = EvalResult(
            run_id="r",
            test_case_id="tc",
            retrieved_context=[],
            generated_answer="Paris is the capital of France.",
        )
        metric = LocalSemanticAnswerRelevance()
        score = await metric.score(tc, result)
        assert score > 0.8

    def test_local_answer_relevance_requires_no_api_key(self):
        """LocalSemanticAnswerRelevance requires_api_key is False."""
        assert LocalSemanticAnswerRelevance().requires_api_key is False


