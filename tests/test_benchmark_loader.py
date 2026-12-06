"""Tests for benchmark dataset loader."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from rag_score.datasets.loader import load_benchmark_dataset


class TestLoadBenchmarkDataset:
    def test_load_benchmark_format_json(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test_dataset",
            "version": "1.0.0",
            "cases": [
                {
                    "id": "case-001",
                    "question": "What is X?",
                    "ground_truth_answer": "Answer X",
                    "expected_doc_ids": ["doc1"],
                    "relevant_context": ["passage 1"],
                    "difficulty_category": "easy",
                }
            ],
        }
        path = tmp_path / "benchmark.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.name == "test_dataset"
        assert dataset.version == "1.0.0"
        assert len(dataset.cases) == 1
        assert dataset.cases[0].id == "case-001"
        assert dataset.cases[0].question == "What is X?"
        assert dataset.cases[0].reference == "Answer X"
        assert dataset.cases[0].expected_doc_ids == ["doc1"]
        assert dataset.cases[0].relevant_context == ["passage 1"]
        assert dataset.cases[0].difficulty_category == "easy"

    def test_load_benchmark_format_yaml(self, tmp_path: Path) -> None:
        pytest.importorskip("yaml")
        import yaml

        data = {
            "schema_version": 1,
            "name": "yaml_dataset",
            "version": "2.0.0",
            "cases": [
                {"id": "case-001", "question": "YAML?"}
            ],
        }
        path = tmp_path / "benchmark.yaml"
        path.write_text(yaml.dump(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.name == "yaml_dataset"
        assert dataset.version == "2.0.0"

    def test_load_legacy_list_json(self, tmp_path: Path) -> None:
        data = [
            {
                "question": "Legacy Q1?",
                "ground_truth_answer": "A1",
                "expected_doc_ids": ["d1"],
                "difficulty_category": "easy",
            },
            {
                "question": "Legacy Q2?",
            },
        ]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dataset = load_benchmark_dataset(path)

            assert len(w) == 1
            assert "legacy list format" in str(w[0].message)
            assert "rageval benchmark convert" in str(w[0].message)

        assert dataset.name == "legacy"
        assert dataset.version == "0.0.0"
        assert len(dataset.cases) == 2
        assert dataset.cases[0].id == "case-0000"
        assert dataset.cases[0].question == "Legacy Q1?"
        assert dataset.cases[0].reference == "A1"
        assert dataset.cases[0].expected_doc_ids == ["d1"]
        assert dataset.cases[0].relevant_context == []
        assert dataset.cases[0].difficulty_category == "easy"
        assert dataset.cases[1].id == "case-0001"
        assert dataset.cases[1].question == "Legacy Q2?"

    def test_load_legacy_list_preserves_test_case_id(self, tmp_path: Path) -> None:
        data = [
            {
                "test_case_id": "my-custom-id",
                "question": "Has ID?",
            },
        ]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.cases[0].id == "my-custom-id"

    def test_load_legacy_list_preserves_dataset_name(self, tmp_path: Path) -> None:
        data = [
            {
                "question": "Has dataset?",
                "dataset_name": "my_dataset",
            },
        ]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        # dataset_name goes into metadata
        assert dataset.cases[0].metadata.get("dataset_name") == "my_dataset"

    def test_load_synthesize_output(self, tmp_path: Path) -> None:
        data = [
            {
                "test_case_id": "syn-001",
                "dataset_name": "synthesized_set",
                "question": "Synthesized Q?",
                "ground_truth_answer": "Synthesized A",
                "expected_doc_ids": ["syn-doc1"],
                "relevant_context": ["synthesized passage"],
                "difficulty_category": "standard",
                "metadata": {"query_type": "standard"},
            }
        ]
        path = tmp_path / "synthesized.json"
        path.write_text(json.dumps(data))

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dataset = load_benchmark_dataset(path)

            assert len(w) == 1
            assert "synthesize output format" in str(w[0].message)
            assert "rageval benchmark convert" in str(w[0].message)

        assert dataset.name == "synthesized_set"
        assert dataset.version == "0.0.0"
        assert len(dataset.cases) == 1
        assert dataset.cases[0].id == "syn-001"
        assert dataset.cases[0].question == "Synthesized Q?"
        assert dataset.cases[0].reference == "Synthesized A"
        assert dataset.cases[0].expected_doc_ids == ["syn-doc1"]
        assert dataset.cases[0].relevant_context == ["synthesized passage"]
        assert dataset.cases[0].difficulty_category == "standard"
        assert dataset.cases[0].metadata.get("query_type") == "standard"
        assert dataset.cases[0].metadata.get("dataset_name") == "synthesized_set"

    def test_load_synthesize_output_fallback_to_filename(self, tmp_path: Path) -> None:
        data = [
            {
                "test_case_id": "syn-001",
                "question": "No dataset name",
            }
        ]
        path = tmp_path / "my_synth_file.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.name == "my_synth_file"

    def test_load_unknown_format_raises(self, tmp_path: Path) -> None:
        data = {"not": "a valid format"}
        path = tmp_path / "unknown.json"
        path.write_text(json.dumps(data))

        with pytest.raises(ValueError, match="Unrecognized dataset format"):
            load_benchmark_dataset(path)

    def test_load_yaml_without_pyyaml_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "test.yaml"
        path.write_text("key: value")

        # Only test if pyyaml is NOT installed
        import importlib.util

        if importlib.util.find_spec("yaml") is None:
            with pytest.raises(ImportError, match="pyyaml is required"):
                load_benchmark_dataset(path)

    def test_unknown_fields_preserved_in_metadata(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [
                {
                    "id": "c1",
                    "question": "Q?",
                    "custom_field": "custom_value",
                    "another_field": 123,
                }
            ],
        }
        path = tmp_path / "benchmark.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.cases[0].metadata.get("custom_field") == "custom_value"
        assert dataset.cases[0].metadata.get("another_field") == 123

    def test_legacy_list_unknown_fields_preserved(self, tmp_path: Path) -> None:
        data = [
            {
                "question": "Q?",
                "custom_field": "value",
            }
        ]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.cases[0].metadata.get("custom_field") == "value"

    def test_synthesize_unknown_fields_preserved(self, tmp_path: Path) -> None:
        data = [
            {
                "test_case_id": "syn-001",
                "question": "Q?",
                "custom_field": "value",
            }
        ]
        path = tmp_path / "synth.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.cases[0].metadata.get("custom_field") == "value"

    def test_legacy_task_alias(self, tmp_path: Path) -> None:
        data = [{"task": "Task as question?"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.cases[0].question == "Task as question?"

    def test_legacy_reference_alias(self, tmp_path: Path) -> None:
        data = [{"question": "Q?", "reference": "Ref answer"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        dataset = load_benchmark_dataset(path)
        assert dataset.cases[0].reference == "Ref answer"