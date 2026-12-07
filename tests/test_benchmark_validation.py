"""Tests for benchmark dataset validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset
from rag_score.datasets.validation import ValidationReport, validate_dataset, validate_file


class TestValidateDataset:
    def test_valid_dataset_passes(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        dataset = BenchmarkDataset(name="test", cases=[case])
        report = validate_dataset(dataset)

        assert report.is_valid is True
        assert report.errors == []
        assert report.warnings == []
        assert report.case_count == 1

    def test_duplicate_ids_fails(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q1")
        case2 = BenchmarkCase(id="c1", question="Q2")
        dataset = BenchmarkDataset(name="test", cases=[case1, case2])
        report = validate_dataset(dataset)

        assert report.is_valid is False
        assert len(report.errors) == 1
        assert "duplicate id 'c1'" in report.errors[0]

    def test_empty_question_fails(self) -> None:
        # Empty question is caught by Pydantic at construction time
        with pytest.raises(ValidationError):
            BenchmarkCase(id="c1", question="  ")

    def test_expected_doc_ids_non_string_fails(self) -> None:
        # Non-string in relevant_context is caught by Pydantic at construction time
        with pytest.raises(ValidationError):
            BenchmarkCase(id="c1", question="Q?", relevant_context=["doc1", 123])

    def test_unknown_difficulty_category_warning(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?", difficulty_category="custom_cat")
        dataset = BenchmarkDataset(name="test", cases=[case])
        report = validate_dataset(dataset)

        assert report.is_valid is True  # warnings don't fail
        assert len(report.warnings) == 1
        assert "unknown difficulty_category 'custom_cat'" in report.warnings[0]

    def test_empty_dataset_fails(self) -> None:
        # Empty cases list is caught by Pydantic validator at construction time
        with pytest.raises(ValidationError):
            BenchmarkDataset(name="test", cases=[])

    def test_multiple_errors_collected(self) -> None:
        # Test that validate_dataset collects multiple errors for valid cases
        case1 = BenchmarkCase(id="c1", question="Q1", difficulty_category="unknown_cat")
        case2 = BenchmarkCase(id="c2", question="Q2", difficulty_category="another_unknown")
        dataset = BenchmarkDataset(name="test", cases=[case1, case2])
        report = validate_dataset(dataset)

        assert report.is_valid is True  # warnings don't fail
        assert len(report.warnings) == 2

    def test_known_difficulty_categories_no_warning(self) -> None:
        from rag_score.datasets.models import KNOWN_DIFFICULTY_CATEGORIES

        for cat in KNOWN_DIFFICULTY_CATEGORIES:
            case = BenchmarkCase(id=f"c-{cat}", question="Q?", difficulty_category=cat)
            dataset = BenchmarkDataset(name="test", cases=[case])
            report = validate_dataset(dataset)
            assert report.is_valid is True
            assert report.warnings == []


class TestValidateFile:
    def test_validate_benchmark_format_file(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [{"id": "c1", "question": "Q?"}],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        report = validate_file(path)
        assert report.is_valid is True

    def test_validate_legacy_list_file(self, tmp_path: Path) -> None:
        data = [{"question": "Q?"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        report = validate_file(path)
        assert report.is_valid is True

    def test_validate_file_with_errors(self, tmp_path: Path) -> None:
        data = [{"question": ""}]  # empty question
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(data))

        # Empty question causes ValidationError at load time
        with pytest.raises(ValidationError):
            validate_file(path)


class TestValidationReport:
    def test_bool_true_when_valid(self) -> None:
        report = ValidationReport(is_valid=True, errors=[], warnings=[], case_count=1)
        assert bool(report) is True

    def test_bool_false_when_invalid(self) -> None:
        report = ValidationReport(is_valid=False, errors=["err"], warnings=[], case_count=1)
        assert bool(report) is False