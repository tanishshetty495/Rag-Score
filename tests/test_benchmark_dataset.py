"""Tests for benchmark dataset models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_score.datasets.models import KNOWN_DIFFICULTY_CATEGORIES, BenchmarkCase, BenchmarkDataset


class TestBenchmarkCase:
    def test_valid_case_minimal(self) -> None:
        case = BenchmarkCase(id="case-001", question="What is X?")
        assert case.id == "case-001"
        assert case.question == "What is X?"
        assert case.reference is None
        assert case.relevant_context == []
        assert case.difficulty_category is None
        assert case.metadata == {}

    def test_valid_case_full(self) -> None:
        case = BenchmarkCase(
            id="case-002",
            question="What is Y?",
            reference="Answer Y",
            relevant_context=["doc1", "doc2"],
            difficulty_category="easy",
            metadata={"source": "test"},
        )
        assert case.id == "case-002"
        assert case.question == "What is Y?"
        assert case.reference == "Answer Y"
        assert case.relevant_context == ["doc1", "doc2"]
        assert case.difficulty_category == "easy"
        assert case.metadata == {"source": "test"}

    def test_alias_ground_truth_answer(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?", ground_truth_answer="A")
        assert case.reference == "A"

    def test_expected_doc_ids_separate_from_relevant_context(self) -> None:
        """expected_doc_ids and relevant_context are separate fields, not aliases."""
        case = BenchmarkCase(
            id="c1",
            question="Q?",
            expected_doc_ids=["doc-1", "doc-2"],
            relevant_context=["passage text 1", "passage text 2"],
        )
        # expected_doc_ids should be document IDs
        assert case.expected_doc_ids == ["doc-1", "doc-2"]
        # relevant_context should be passage texts (separate field)
        assert case.relevant_context == ["passage text 1", "passage text 2"]

    def test_expected_doc_ids_does_not_populate_relevant_context(self) -> None:
        """Setting expected_doc_ids does not affect relevant_context (they are not aliases)."""
        case = BenchmarkCase(id="c1", question="Q?", expected_doc_ids=["d1"])
        assert case.expected_doc_ids == ["d1"]
        assert case.relevant_context == []

    def test_relevant_context_does_not_populate_expected_doc_ids(self) -> None:
        """Setting relevant_context does not affect expected_doc_ids (they are not aliases)."""
        case = BenchmarkCase(id="c1", question="Q?", relevant_context=["passage 1"])
        assert case.relevant_context == ["passage 1"]
        assert case.expected_doc_ids == []

    def test_extra_fields_go_to_metadata(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?", unknown_field="value")
        assert case.metadata.get("unknown_field") == "value"

    def test_id_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="case id must be non-empty"):
            BenchmarkCase(id="", question="Q?")

    def test_question_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="question must be non-empty"):
            BenchmarkCase(id="c1", question="")

    def test_expected_doc_ids_non_string_raises(self) -> None:
        # Pydantic v2 validates types before custom validators
        with pytest.raises(ValidationError):
            BenchmarkCase(id="c1", question="Q?", expected_doc_ids=["doc1", 123])

    def test_compute_hash_stable(self) -> None:
        case = BenchmarkCase(
            id="case-001",
            question="What is X?",
            reference="Answer",
            relevant_context=["doc1"],
            difficulty_category="easy",
            metadata={"a": 1, "b": 2},
        )
        h1 = case.compute_hash()
        h2 = case.compute_hash()
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex

    def test_compute_hash_different_content_different_hash(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q1")
        case2 = BenchmarkCase(id="c2", question="Q2")
        assert case1.compute_hash() != case2.compute_hash()


class TestBenchmarkDataset:
    def test_valid_dataset_minimal(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        dataset = BenchmarkDataset(name="test", cases=[case])
        assert dataset.name == "test"
        assert dataset.schema_version == 1
        assert dataset.version == "0.0.0"
        assert len(dataset.cases) == 1

    def test_valid_dataset_full(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        dataset = BenchmarkDataset(
            schema_version=1,
            name="full",
            version="1.0.0",
            description="A test dataset",
            license="MIT",
            tags=["tag1"],
            metadata={"custom": "value"},
            cases=[case],
        )
        assert dataset.schema_version == 1
        assert dataset.name == "full"
        assert dataset.version == "1.0.0"
        assert dataset.description == "A test dataset"
        assert dataset.license == "MIT"
        assert dataset.tags == ["tag1"]
        assert dataset.metadata == {"custom": "value"}

    def test_schema_version_unsupported_raises(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        with pytest.raises(ValueError, match="unsupported schema_version: 2"):
            BenchmarkDataset(schema_version=2, name="test", cases=[case])

    def test_empty_cases_raises(self) -> None:
        with pytest.raises(ValueError, match="dataset must contain at least one case"):
            BenchmarkDataset(name="test", cases=[])

    def test_extra_fields_go_to_metadata(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        dataset = BenchmarkDataset(name="test", cases=[case], unknown_field="value")
        assert dataset.metadata.get("unknown_field") == "value"

    def test_compute_hash_order_independent(self) -> None:
        case1 = BenchmarkCase(id="case-a", question="Q1")
        case2 = BenchmarkCase(id="case-b", question="Q2")
        dataset1 = BenchmarkDataset(name="test", cases=[case1, case2])
        dataset2 = BenchmarkDataset(name="test", cases=[case2, case1])
        assert dataset1.compute_hash() == dataset2.compute_hash()

    def test_compute_hash_different_content_different_hash(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q1")
        case2 = BenchmarkCase(id="c1", question="Q2")  # different question
        dataset1 = BenchmarkDataset(name="test", cases=[case1])
        dataset2 = BenchmarkDataset(name="test", cases=[case2])
        assert dataset1.compute_hash() != dataset2.compute_hash()

    def test_get_case_by_id(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        dataset = BenchmarkDataset(name="test", cases=[case])
        assert dataset.get_case_by_id("c1") == case
        assert dataset.get_case_by_id("nonexistent") is None

    def test_get_difficulty_counts(self) -> None:
        cases = [
            BenchmarkCase(id="c1", question="Q1", difficulty_category="easy"),
            BenchmarkCase(id="c2", question="Q2", difficulty_category="easy"),
            BenchmarkCase(id="c3", question="Q3", difficulty_category="hard"),
            BenchmarkCase(id="c4", question="Q4"),  # None category
        ]
        dataset = BenchmarkDataset(name="test", cases=cases)
        counts = dataset.get_difficulty_counts()
        assert counts == {"easy": 2, "hard": 1, "unknown": 1}

    def test_validate_all_pass(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        dataset = BenchmarkDataset(name="test", cases=[case])
        errors, warnings = dataset.validate_all()
        assert errors == []
        assert warnings == []

    def test_validate_duplicate_ids(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q1")
        case2 = BenchmarkCase(id="c1", question="Q2")
        dataset = BenchmarkDataset(name="test", cases=[case1, case2])
        errors, _warnings = dataset.validate_all()
        assert len(errors) == 1
        assert "duplicate id 'c1'" in errors[0]

    def test_validate_empty_question(self) -> None:
        # Empty question is caught by Pydantic validator at construction time
        with pytest.raises(ValidationError):
            BenchmarkCase(id="c1", question=" ")

    def test_validate_unknown_difficulty_category_warning(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?", difficulty_category="custom_category")
        dataset = BenchmarkDataset(name="test", cases=[case])
        errors, warnings = dataset.validate_all()
        assert errors == []
        assert len(warnings) == 1
        assert "unknown difficulty_category" in warnings[0]
        assert "custom_category" in warnings[0]

    def test_known_difficulty_categories(self) -> None:
        # Test that all known categories don't produce warnings
        for cat in KNOWN_DIFFICULTY_CATEGORIES:
            case = BenchmarkCase(id=f"c-{cat}", question="Q?", difficulty_category=cat)
            dataset = BenchmarkDataset(name="test", cases=[case])
            errors, warnings = dataset.validate_all()
            assert errors == []
            assert warnings == []

    def test_validate_expected_doc_ids_non_string(self) -> None:
        # Non-string in relevant_context is caught by Pydantic at construction time
        with pytest.raises(ValidationError):
            BenchmarkCase(id="c1", question="Q?", relevant_context=["doc1", 123])


class TestKnownDifficultyCategories:
    def test_known_categories_are_frozen(self) -> None:
        assert isinstance(KNOWN_DIFFICULTY_CATEGORIES, frozenset)

    def test_contains_standard_categories(self) -> None:
        assert "standard" in KNOWN_DIFFICULTY_CATEGORIES
        assert "adversarial" in KNOWN_DIFFICULTY_CATEGORIES
        assert "multi_hop" in KNOWN_DIFFICULTY_CATEGORIES
        assert "unanswerable" in KNOWN_DIFFICULTY_CATEGORIES
        assert "easy" in KNOWN_DIFFICULTY_CATEGORIES
        assert "medium" in KNOWN_DIFFICULTY_CATEGORIES
        assert "hard" in KNOWN_DIFFICULTY_CATEGORIES