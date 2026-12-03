"""
Tests for the new unified evaluation data models (EvaluationCase, MetricResult, EvaluationResult).

These tests verify:
- Construction, defaults, validation errors
- Alias handling in both directions
- Round trip: old type -> new -> old, and new -> JSON -> new
- Loading old-format fixtures
- Unknown-field handling and schema_version
- Property: every field of each old type is representable in the new type
"""

from __future__ import annotations

import pytest

from rag_score.core.case import EvaluationCase
from rag_score.core.result import EvaluationResult, MetricResult
from rag_score.core.types import EvalResult, MetricScore, RetrievedChunk, TestCase


class TestEvaluationCase:
    """Tests for EvaluationCase model."""

    def test_minimal_construction(self):
        """Test minimal valid construction with just id and question."""
        case = EvaluationCase(id="test_001", question="What is X?")
        assert case.id == "test_001"
        assert case.question == "What is X?"
        assert case.task is None
        assert case.contexts == []
        assert case.answer is None
        assert case.reference is None
        assert case.ground_truth_answer is None
        assert case.expected_doc_ids == []
        assert case.difficulty_category is None
        assert case.metadata == {}
        assert case.schema_version == 1

    def test_full_construction(self):
        """Test construction with all fields."""
        case = EvaluationCase(
            id="test_002",
            question="What is X?",
            task="Find information about X",
            contexts=["Context 1", "Context 2"],
            answer="X is Y",
            reference="X is Y",
            expected_doc_ids=["doc_1", "doc_2"],
            difficulty_category="easy",
            metadata={"source": "test"},
        )
        assert case.id == "test_002"
        assert case.question == "What is X?"
        assert case.task == "Find information about X"
        assert case.contexts == ["Context 1", "Context 2"]
        assert case.answer == "X is Y"
        assert case.reference == "X is Y"
        assert case.ground_truth_answer == "X is Y"  # synced
        assert case.expected_doc_ids == ["doc_1", "doc_2"]
        assert case.difficulty_category == "easy"
        assert case.metadata == {"source": "test"}
        assert case.schema_version == 1

    def test_empty_id_raises(self):
        """Test that empty id raises validation error."""
        with pytest.raises(ValueError, match="String should have at least 1 character"):
            EvaluationCase(id="", question="What is X?")

    def test_whitespace_id_stripped(self):
        """Test that whitespace-only id is stripped."""
        case = EvaluationCase(id="  test_003  ", question="What is X?")
        assert case.id == "test_003"

    def test_question_or_task_required(self):
        """Test that at least one of question or task is required."""
        with pytest.raises(ValueError, match="question.*task"):
            EvaluationCase(id="test_004")

    def test_task_only_works(self):
        """Test that task alone is sufficient."""
        case = EvaluationCase(id="test_005", task="Find X")
        assert case.task == "Find X"
        assert case.question is None

    def test_reference_alias(self):
        """Test that reference alias works for ground_truth_answer."""
        case = EvaluationCase(id="test_006", question="Q?", reference="Answer")
        assert case.reference == "Answer"
        assert case.ground_truth_answer == "Answer"

    def test_ground_truth_answer_alias(self):
        """Test that ground_truth_answer alias works for reference."""
        case = EvaluationCase(id="test_007", question="Q?", ground_truth_answer="Answer")
        assert case.ground_truth_answer == "Answer"
        assert case.reference == "Answer"

    def test_both_aliases_reference_wins(self):
        """Test that reference takes precedence when both are set."""
        case = EvaluationCase(
            id="test_008", question="Q?", reference="Ref Answer", ground_truth_answer="GT Answer"
        )
        assert case.reference == "Ref Answer"
        assert case.ground_truth_answer == "Ref Answer"

    def test_contexts_normalization(self):
        """Test that contexts are normalized to list of strings."""
        case = EvaluationCase(id="test_009", question="Q?", contexts=["ctx1", 123, None])
        assert case.contexts == ["ctx1", "123", "None"]

    def test_expected_doc_ids_normalization(self):
        """Test that expected_doc_ids are normalized to list of strings."""
        case = EvaluationCase(id="test_010", question="Q?", expected_doc_ids=["doc1", 456])
        assert case.expected_doc_ids == ["doc1", "456"]

    def test_unknown_fields_preserved_in_metadata(self):
        """Test that unknown fields are preserved in metadata."""
        case = EvaluationCase(
            id="test_011", question="Q?", custom_field="custom_value", another_field=123
        )
        assert case.metadata.get("custom_field") == "custom_value"
        assert case.metadata.get("another_field") == 123

    def test_schema_version_default(self):
        """Test that schema_version defaults to 1."""
        case = EvaluationCase(id="test_012", question="Q?")
        assert case.schema_version == 1

    def test_schema_version_custom(self):
        """Test that schema_version can be set."""
        case = EvaluationCase(id="test_013", question="Q?", schema_version=2)
        assert case.schema_version == 2

    def test_round_trip_json(self):
        """Test round-trip: EvaluationCase -> JSON -> EvaluationCase."""
        original = EvaluationCase(
            id="test_014",
            question="What is X?",
            task="Find X",
            contexts=["ctx1"],
            answer="X is Y",
            reference="X is Y",
            expected_doc_ids=["doc_1"],
            difficulty_category="medium",
            metadata={"key": "value"},
        )
        json_str = original.to_json()
        restored = EvaluationCase.from_json(json_str)
        assert restored.id == original.id
        assert restored.question == original.question
        assert restored.task == original.task
        assert restored.contexts == original.contexts
        assert restored.answer == original.answer
        assert restored.reference == original.reference
        assert restored.ground_truth_answer == original.ground_truth_answer
        assert restored.expected_doc_ids == original.expected_doc_ids
        assert restored.difficulty_category == original.difficulty_category
        assert restored.metadata == original.metadata
        assert restored.schema_version == original.schema_version

    def test_round_trip_dict(self):
        """Test round-trip: EvaluationCase -> dict -> EvaluationCase."""
        original = EvaluationCase(
            id="test_015", question="What is X?", reference="Answer", metadata={"key": "value"}
        )
        data = original.to_dict()
        restored = EvaluationCase.from_dict(data)
        assert restored.id == original.id
        assert restored.question == original.question
        assert restored.reference == original.reference
        assert restored.metadata == original.metadata

    def test_from_test_case_conversion(self):
        """Test conversion from existing TestCase type."""
        test_case = TestCase(
            test_case_id="tc_001",
            dataset_name="my_dataset",
            question="What is X?",
            ground_truth_answer="X is Y",
            expected_doc_ids=["doc_1", "doc_2"],
            difficulty_category="easy",
            metadata={"source": "test"},
        )
        eval_case = EvaluationCase.from_test_case(test_case)
        assert eval_case.id == "tc_001"
        assert eval_case.question == "What is X?"
        assert eval_case.reference == "X is Y"
        assert eval_case.ground_truth_answer == "X is Y"
        assert eval_case.expected_doc_ids == ["doc_1", "doc_2"]
        assert eval_case.difficulty_category == "easy"
        assert eval_case.metadata.get("dataset_name") == "my_dataset"
        assert eval_case.metadata.get("source") == "test"

    def test_to_test_case_conversion(self):
        """Test conversion to existing TestCase type."""
        eval_case = EvaluationCase(
            id="ec_001",
            question="What is X?",
            reference="X is Y",
            expected_doc_ids=["doc_1"],
            difficulty_category="hard",
            contexts=["ctx1"],
            answer="X is Y",
            metadata={"source": "test"},
        )
        test_case = eval_case.to_test_case()
        assert test_case.test_case_id == "ec_001"
        assert test_case.question == "What is X?"
        assert test_case.ground_truth_answer == "X is Y"
        assert test_case.expected_doc_ids == ["doc_1"]
        assert test_case.difficulty_category == "hard"
        assert test_case.metadata.get("source") == "test"
        # contexts and answer are stored in metadata
        assert test_case.metadata.get("contexts") == ["ctx1"]
        assert test_case.metadata.get("answer") == "X is Y"

    def test_round_trip_test_case(self):
        """Test round-trip: TestCase -> EvaluationCase -> TestCase."""
        original = TestCase(
            test_case_id="tc_002",
            dataset_name="ds",
            question="Q?",
            ground_truth_answer="A",
            expected_doc_ids=["doc1"],
            difficulty_category="easy",
            metadata={"extra": "data"},
        )
        eval_case = EvaluationCase.from_test_case(original)
        restored = eval_case.to_test_case()
        assert restored.test_case_id == original.test_case_id
        assert restored.dataset_name == original.dataset_name
        assert restored.question == original.question
        assert restored.ground_truth_answer == original.ground_truth_answer
        assert restored.expected_doc_ids == original.expected_doc_ids
        assert restored.difficulty_category == original.difficulty_category
        assert restored.metadata.get("extra") == "data"

    def test_old_format_fixture_loading(self):
        """Test loading old-format dataset fixture (JSON with question, ground_truth_answer)."""
        old_format_data = {
            "id": "old_001",
            "question": "What is X?",
            "ground_truth_answer": "X is Y",
            "expected_doc_ids": ["doc_1"],
            "difficulty_category": "easy",
            "metadata": {"source": "test"},
        }
        case = EvaluationCase.from_dict(old_format_data)
        assert case.id == "old_001"
        assert case.question == "What is X?"
        assert case.reference == "X is Y"
        assert case.ground_truth_answer == "X is Y"
        assert case.expected_doc_ids == ["doc_1"]
        assert case.difficulty_category == "easy"


class TestMetricResult:
    """Tests for MetricResult model."""

    def test_minimal_construction(self):
        """Test minimal valid construction."""
        result = MetricResult(metric_name="faithfulness", score=0.85)
        assert result.metric_name == "faithfulness"
        assert result.score == 0.85
        assert result.passed is None
        assert result.reasoning is None
        assert result.judge_reasoning is None
        assert result.metadata == {}
        assert result.error is None
        assert result.schema_version == 1

    def test_full_construction(self):
        """Test construction with all fields."""
        result = MetricResult(
            metric_name="precision_at_5",
            score=0.9,
            passed=True,
            reasoning="High precision",
            metadata={"threshold": 0.8},
            error=None,
        )
        assert result.metric_name == "precision_at_5"
        assert result.score == 0.9
        assert result.passed is True
        assert result.reasoning == "High precision"
        assert result.judge_reasoning == "High precision"  # synced
        assert result.metadata == {"threshold": 0.8}
        assert result.error is None
        assert result.schema_version == 1

    def test_empty_metric_name_raises(self):
        """Test that empty metric_name raises validation error."""
        with pytest.raises(ValueError, match="String should have at least 1 character"):
            MetricResult(metric_name="", score=0.5)

    def test_score_validation(self):
        """Test that score must be a number."""
        with pytest.raises(ValueError, match="Input should be a valid number"):
            MetricResult(metric_name="test", score="not_a_number")

    def test_reasoning_alias(self):
        """Test that reasoning alias works for judge_reasoning."""
        result = MetricResult(metric_name="test", score=0.5, reasoning="Good")
        assert result.reasoning == "Good"
        assert result.judge_reasoning == "Good"

    def test_judge_reasoning_alias(self):
        """Test that judge_reasoning alias works for reasoning."""
        result = MetricResult(metric_name="test", score=0.5, judge_reasoning="Good")
        assert result.judge_reasoning == "Good"
        assert result.reasoning == "Good"

    def test_both_aliases_reasoning_wins(self):
        """Test that reasoning takes precedence when both are set."""
        result = MetricResult(
            metric_name="test", score=0.5, reasoning="Reasoning wins", judge_reasoning="Judge says"
        )
        assert result.reasoning == "Reasoning wins"
        assert result.judge_reasoning == "Reasoning wins"

    def test_unknown_fields_preserved_in_metadata(self):
        """Test that unknown fields are preserved in metadata."""
        result = MetricResult(
            metric_name="test", score=0.5, custom_field="custom", another=123
        )
        assert result.metadata.get("custom_field") == "custom"
        assert result.metadata.get("another") == 123

    def test_round_trip_json(self):
        """Test round-trip: MetricResult -> JSON -> MetricResult."""
        original = MetricResult(
            metric_name="faithfulness",
            score=0.85,
            passed=True,
            reasoning="High quality",
            metadata={"key": "value"},
        )
        json_str = original.to_json()
        restored = MetricResult.from_json(json_str)
        assert restored.metric_name == original.metric_name
        assert restored.score == original.score
        assert restored.passed == original.passed
        assert restored.reasoning == original.reasoning
        assert restored.judge_reasoning == original.judge_reasoning
        assert restored.metadata == original.metadata
        assert restored.error == original.error
        assert restored.schema_version == original.schema_version

    def test_round_trip_dict(self):
        """Test round-trip: MetricResult -> dict -> MetricResult."""
        original = MetricResult(metric_name="test", score=0.5, reasoning="Good")
        data = original.to_dict()
        restored = MetricResult.from_dict(data)
        assert restored.metric_name == original.metric_name
        assert restored.score == original.score
        assert restored.reasoning == original.reasoning

    def test_from_metric_score_conversion(self):
        """Test conversion from existing MetricScore type."""
        metric_score = MetricScore(
            score_id="score_001",
            evaluation_id="eval_001",
            metric_name="faithfulness",
            score_value=0.9,
            judge_reasoning="Well grounded",
        )
        result = MetricResult.from_metric_score(metric_score)
        assert result.metric_name == "faithfulness"
        assert result.score == 0.9
        assert result.judge_reasoning == "Well grounded"
        assert result.reasoning == "Well grounded"

    def test_to_metric_score_conversion(self):
        """Test conversion to existing MetricScore type."""
        result = MetricResult(
            metric_name="precision_at_5",
            score=0.8,
            judge_reasoning="Good precision",
        )
        metric_score = result.to_metric_score(evaluation_id="eval_002")
        assert metric_score.evaluation_id == "eval_002"
        assert metric_score.metric_name == "precision_at_5"
        assert metric_score.score_value == 0.8
        assert metric_score.judge_reasoning == "Good precision"

    def test_round_trip_metric_score(self):
        """Test round-trip: MetricScore -> MetricResult -> MetricScore."""
        original = MetricScore(
            score_id="s1",
            evaluation_id="e1",
            metric_name="mrr",
            score_value=0.75,
            judge_reasoning="Reasonable",
        )
        metric_result = MetricResult.from_metric_score(original)
        restored = metric_result.to_metric_score(evaluation_id="e1")
        assert restored.metric_name == original.metric_name
        assert restored.score_value == original.score_value
        assert restored.judge_reasoning == original.judge_reasoning


class TestEvaluationResult:
    """Tests for EvaluationResult model."""

    def test_minimal_construction(self):
        """Test minimal valid construction."""
        result = EvaluationResult(case_id="case_001")
        assert result.case_id == "case_001"
        assert result.case is None
        assert result.retrieved_chunks == []
        assert result.generated_answer is None
        assert result.metric_results == []
        assert result.retrieval_latency_ms is None
        assert result.generation_latency_ms is None
        assert result.total_latency_ms is None
        assert result.total_tokens is None
        assert result.estimated_cost_usd is None
        assert result.error is None
        assert result.run_id is None
        assert result.schema_version == 1

    def test_full_construction(self):
        """Test construction with all fields."""
        chunks = [
            RetrievedChunk(doc_id="doc_1", text="Context 1", score=0.9),
            RetrievedChunk(doc_id="doc_2", text="Context 2", score=0.8),
        ]
        metrics = [
            MetricResult(metric_name="faithfulness", score=0.85),
            MetricResult(metric_name="precision_at_5", score=0.9),
        ]
        result = EvaluationResult(
            case_id="case_002",
            retrieved_chunks=chunks,
            generated_answer="X is Y",
            metric_results=metrics,
            retrieval_latency_ms=100.0,
            generation_latency_ms=200.0,
            total_tokens=500,
            estimated_cost_usd=0.001,
            run_id="run_001",
        )
        assert result.case_id == "case_002"
        assert len(result.retrieved_chunks) == 2
        assert result.retrieved_chunks[0].doc_id == "doc_1"
        assert result.generated_answer == "X is Y"
        assert len(result.metric_results) == 2
        assert result.retrieval_latency_ms == 100.0
        assert result.generation_latency_ms == 200.0
        assert result.total_latency_ms == 300.0  # auto-computed
        assert result.total_tokens == 500
        assert result.estimated_cost_usd == 0.001
        assert result.run_id == "run_001"

    def test_empty_case_id_raises(self):
        """Test that empty case_id raises validation error."""
        with pytest.raises(ValueError, match="at least 1 character"):
            EvaluationResult(case_id="")

    def test_negative_latency_raises(self):
        """Test that negative latency raises validation error."""
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            EvaluationResult(case_id="case_003", retrieval_latency_ms=-10.0)

    def test_negative_tokens_raises(self):
        """Test that negative tokens raises validation error."""
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            EvaluationResult(case_id="case_004", total_tokens=-1)

    def test_negative_cost_raises(self):
        """Test that negative cost raises validation error."""
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            EvaluationResult(case_id="case_005", estimated_cost_usd=-0.01)

    def test_total_latency_auto_computed(self):
        """Test that total_latency_ms is auto-computed from parts."""
        result = EvaluationResult(
            case_id="case_006",
            retrieval_latency_ms=150.0,
            generation_latency_ms=250.0,
        )
        assert result.total_latency_ms == 400.0

    def test_total_latency_explicit_not_overridden(self):
        """Test that explicit total_latency_ms is not overridden."""
        result = EvaluationResult(
            case_id="case_007",
            retrieval_latency_ms=100.0,
            generation_latency_ms=200.0,
            total_latency_ms=500.0,  # explicitly set
        )
        assert result.total_latency_ms == 500.0

    def test_retrieved_chunks_normalization(self):
        """Test that retrieved_chunks can be created from dicts."""
        result = EvaluationResult(
            case_id="case_008",
            retrieved_chunks=[
                {"doc_id": "doc_1", "text": "Context 1", "score": 0.9},
                RetrievedChunk(doc_id="doc_2", text="Context 2"),
            ],
        )
        assert len(result.retrieved_chunks) == 2
        assert result.retrieved_chunks[0].doc_id == "doc_1"
        assert result.retrieved_chunks[0].score == 0.9
        assert result.retrieved_chunks[1].doc_id == "doc_2"
        assert result.retrieved_chunks[1].score is None

    def test_metric_results_normalization(self):
        """Test that metric_results can be created from dicts."""
        result = EvaluationResult(
            case_id="case_009",
            metric_results=[
                {"metric_name": "faithfulness", "score": 0.85},
                MetricResult(metric_name="precision_at_5", score=0.9),
            ],
        )
        assert len(result.metric_results) == 2
        assert result.metric_results[0].metric_name == "faithfulness"
        assert result.metric_results[0].score == 0.85
        assert result.metric_results[1].metric_name == "precision_at_5"

    def test_invalid_retrieved_chunks_type_raises(self):
        """Test that invalid retrieved_chunks type raises TypeError."""
        with pytest.raises(TypeError, match="Expected list"):
            EvaluationResult(case_id="case_010", retrieved_chunks="not_a_list")

    def test_invalid_metric_results_type_raises(self):
        """Test that invalid metric_results type raises TypeError."""
        with pytest.raises(TypeError, match="Expected list"):
            EvaluationResult(case_id="case_011", metric_results="not_a_list")

    def test_round_trip_json(self):
        """Test round-trip: EvaluationResult -> JSON -> EvaluationResult."""
        original = EvaluationResult(
            case_id="case_012",
            retrieved_chunks=[RetrievedChunk(doc_id="d1", text="ctx")],
            generated_answer="Answer",
            metric_results=[MetricResult(metric_name="test", score=0.5)],
            retrieval_latency_ms=100.0,
            generation_latency_ms=200.0,
            total_tokens=100,
            estimated_cost_usd=0.0005,
            run_id="run_002",
        )
        json_str = original.to_json()
        restored = EvaluationResult.from_json(json_str)
        assert restored.case_id == original.case_id
        assert len(restored.retrieved_chunks) == len(original.retrieved_chunks)
        assert restored.generated_answer == original.generated_answer
        assert len(restored.metric_results) == len(original.metric_results)
        assert restored.retrieval_latency_ms == original.retrieval_latency_ms
        assert restored.generation_latency_ms == original.generation_latency_ms
        assert restored.total_latency_ms == original.total_latency_ms
        assert restored.total_tokens == original.total_tokens
        assert restored.estimated_cost_usd == original.estimated_cost_usd
        assert restored.run_id == original.run_id

    def test_round_trip_dict(self):
        """Test round-trip: EvaluationResult -> dict -> EvaluationResult."""
        original = EvaluationResult(
            case_id="case_013",
            retrieved_chunks=[RetrievedChunk(doc_id="d1", text="ctx")],
            metric_results=[MetricResult(metric_name="test", score=0.5)],
        )
        data = original.to_dict()
        restored = EvaluationResult.from_dict(data)
        assert restored.case_id == original.case_id
        assert len(restored.retrieved_chunks) == len(original.retrieved_chunks)
        assert len(restored.metric_results) == len(original.metric_results)

    def test_from_eval_result_conversion(self):
        """Test conversion from existing EvalResult type."""
        eval_result = EvalResult(
            evaluation_id="eval_001",
            run_id="run_001",
            test_case_id="tc_001",
            retrieved_context=[
                RetrievedChunk(doc_id="doc_1", text="Context 1", score=0.9),
            ],
            generated_answer="X is Y",
            retrieval_latency_ms=100.0,
            generation_latency_ms=200.0,
            total_tokens=300,
            estimated_cost_usd=0.001,
            error=None,
        )
        result = EvaluationResult.from_eval_result(eval_result)
        assert result.case_id == "tc_001"
        assert len(result.retrieved_chunks) == 1
        assert result.retrieved_chunks[0].doc_id == "doc_1"
        assert result.generated_answer == "X is Y"
        assert result.retrieval_latency_ms == 100.0
        assert result.generation_latency_ms == 200.0
        assert result.total_tokens == 300
        assert result.estimated_cost_usd == 0.001
        assert result.error is None
        assert result.run_id == "run_001"

    def test_to_eval_result_conversion(self):
        """Test conversion to existing EvalResult type."""
        result = EvaluationResult(
            case_id="tc_002",
            retrieved_chunks=[RetrievedChunk(doc_id="doc_1", text="Context 1")],
            generated_answer="X is Y",
            retrieval_latency_ms=100.0,
            generation_latency_ms=200.0,
            total_tokens=300,
            estimated_cost_usd=0.001,
            error="Some error",
            run_id="run_002",
        )
        eval_result = result.to_eval_result()
        assert eval_result.test_case_id == "tc_002"
        assert len(eval_result.retrieved_context) == 1
        assert eval_result.generated_answer == "X is Y"
        assert eval_result.retrieval_latency_ms == 100.0
        assert eval_result.generation_latency_ms == 200.0
        assert eval_result.total_tokens == 300
        assert eval_result.estimated_cost_usd == 0.001
        assert eval_result.error == "Some error"
        assert eval_result.run_id == "run_002"

    def test_round_trip_eval_result(self):
        """Test round-trip: EvalResult -> EvaluationResult -> EvalResult."""
        original = EvalResult(
            evaluation_id="e1",
            run_id="r1",
            test_case_id="tc1",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="ctx")],
            generated_answer="A",
            retrieval_latency_ms=50.0,
            generation_latency_ms=100.0,
        )
        eval_result = EvaluationResult.from_eval_result(original)
        restored = eval_result.to_eval_result()
        assert restored.test_case_id == original.test_case_id
        assert restored.run_id == original.run_id
        assert len(restored.retrieved_context) == len(original.retrieved_context)
        assert restored.generated_answer == original.generated_answer
        assert restored.retrieval_latency_ms == original.retrieval_latency_ms
        assert restored.generation_latency_ms == original.generation_latency_ms


class TestOldFormatFixtures:
    """Tests for loading old-format fixtures."""

    def test_old_eval_result_json(self):
        """Test loading old EvalResult JSON format."""
        old_json = {
            "evaluation_id": "eval_001",
            "run_id": "run_001",
            "test_case_id": "tc_001",
            "retrieved_context": [
                {"doc_id": "doc_1", "text": "Context 1", "score": 0.9}
            ],
            "generated_answer": "Answer",
            "retrieval_latency_ms": 100.0,
            "generation_latency_ms": 200.0,
            "total_tokens": 500,
            "estimated_cost_usd": 0.001,
            "error": None,
        }
        # This should work with EvaluationResult.from_dict
        result = EvaluationResult.from_dict(old_json)
        assert result.case_id == "tc_001"
        assert result.run_id == "run_001"
        assert len(result.retrieved_chunks) == 1
        assert result.generated_answer == "Answer"

    def test_old_metric_score_json(self):
        """Test loading old MetricScore JSON format."""
        old_json = {
            "score_id": "score_001",
            "evaluation_id": "eval_001",
            "metric_name": "faithfulness",
            "score_value": 0.85,
            "judge_reasoning": "Good",
        }
        result = MetricResult.from_dict(old_json)
        assert result.metric_name == "faithfulness"
        assert result.score == 0.85
        assert result.judge_reasoning == "Good"

    def test_old_test_case_json(self):
        """Test loading old TestCase JSON format (from dataset files)."""
        old_json = {
            "question": "What is X?",
            "ground_truth_answer": "X is Y",
            "expected_doc_ids": ["doc_1"],
            "difficulty_category": "easy",
        }
        case = EvaluationCase.from_dict(old_json)
        assert case.question == "What is X?"
        assert case.reference == "X is Y"
        assert case.ground_truth_answer == "X is Y"
        assert case.expected_doc_ids == ["doc_1"]
        assert case.difficulty_category == "easy"

    def test_roadmap_format_json(self):
        """Test loading roadmap JSON format (id, question, contexts, answer, reference, metadata)."""
        roadmap_json = {
            "id": "example_001",
            "question": "What is X?",
            "contexts": ["retrieved document..."],
            "answer": "X is...",
            "reference": "X is...",
            "metadata": {},
        }
        case = EvaluationCase.from_dict(roadmap_json)
        assert case.id == "example_001"
        assert case.question == "What is X?"
        assert case.contexts == ["retrieved document..."]
        assert case.answer == "X is..."
        assert case.reference == "X is..."
        assert case.metadata == {}


class TestFieldCoverage:
    """Test that every field of each old type is representable in the new type."""

    def test_test_case_fields_covered(self):
        """Verify all TestCase fields have corresponding EvaluationCase fields."""
        test_case = TestCase(
            test_case_id="tc1",
            dataset_name="ds",
            question="Q?",
            ground_truth_answer="A",
            expected_doc_ids=["d1"],
            difficulty_category="easy",
            metadata={"k": "v"},
        )
        eval_case = EvaluationCase.from_test_case(test_case)
        restored = eval_case.to_test_case()
        # All original fields should be preserved
        assert restored.test_case_id == test_case.test_case_id
        assert restored.dataset_name == test_case.dataset_name
        assert restored.question == test_case.question
        assert restored.ground_truth_answer == test_case.ground_truth_answer
        assert restored.expected_doc_ids == test_case.expected_doc_ids
        assert restored.difficulty_category == test_case.difficulty_category
        assert restored.metadata.get("k") == "v"

    def test_eval_result_fields_covered(self):
        """Verify all EvalResult fields have corresponding EvaluationResult fields."""
        eval_result = EvalResult(
            evaluation_id="e1",
            run_id="r1",
            test_case_id="tc1",
            retrieved_context=[RetrievedChunk(doc_id="d1", text="ctx", score=0.9)],
            generated_answer="A",
            retrieval_latency_ms=100.0,
            generation_latency_ms=200.0,
            total_tokens=300,
            estimated_cost_usd=0.001,
            error="err",
        )
        eval_result_new = EvaluationResult.from_eval_result(eval_result)
        restored = eval_result_new.to_eval_result()
        # All original fields should be preserved (except evaluation_id which is generated)
        assert restored.run_id == eval_result.run_id
        assert restored.test_case_id == eval_result.test_case_id
        assert len(restored.retrieved_context) == len(eval_result.retrieved_context)
        assert restored.generated_answer == eval_result.generated_answer
        assert restored.retrieval_latency_ms == eval_result.retrieval_latency_ms
        assert restored.generation_latency_ms == eval_result.generation_latency_ms
        assert restored.total_tokens == eval_result.total_tokens
        assert restored.estimated_cost_usd == eval_result.estimated_cost_usd
        assert restored.error == eval_result.error

    def test_metric_score_fields_covered(self):
        """Verify all MetricScore fields have corresponding MetricResult fields."""
        metric_score = MetricScore(
            score_id="s1",
            evaluation_id="e1",
            metric_name="faithfulness",
            score_value=0.85,
            judge_reasoning="Good",
        )
        metric_result = MetricResult.from_metric_score(metric_score)
        restored = metric_result.to_metric_score(evaluation_id="e1")
        # All original fields should be preserved (except score_id which is generated)
        assert restored.evaluation_id == metric_score.evaluation_id
        assert restored.metric_name == metric_score.metric_name
        assert restored.score_value == metric_score.score_value
        assert restored.judge_reasoning == metric_score.judge_reasoning