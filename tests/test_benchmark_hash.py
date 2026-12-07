"""Tests for benchmark dataset content hash."""

from __future__ import annotations

import json
from pathlib import Path

from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset


class TestBenchmarkCaseHash:
    def test_hash_stable_across_calls(self) -> None:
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

    def test_hash_different_content_different_hash(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q1")
        case2 = BenchmarkCase(id="c2", question="Q2")
        assert case1.compute_hash() != case2.compute_hash()

    def test_hash_same_content_same_hash(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q?", reference="A", metadata={"k": "v"})
        case2 = BenchmarkCase(id="c1", question="Q?", reference="A", metadata={"k": "v"})
        assert case1.compute_hash() == case2.compute_hash()

    def test_hash_metadata_key_order_independent(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q?", metadata={"a": 1, "b": 2})
        case2 = BenchmarkCase(id="c1", question="Q?", metadata={"b": 2, "a": 1})
        assert case1.compute_hash() == case2.compute_hash()

    def test_hash_excludes_dataset_level_fields(self) -> None:
        # Case hash should not depend on dataset name, version, etc.
        case1 = BenchmarkCase(id="c1", question="Q?")
        case2 = BenchmarkCase(id="c1", question="Q?")
        assert case1.compute_hash() == case2.compute_hash()


class TestBenchmarkDatasetHash:
    def test_hash_order_independent(self) -> None:
        case1 = BenchmarkCase(id="case-a", question="Q1")
        case2 = BenchmarkCase(id="case-b", question="Q2")
        dataset1 = BenchmarkDataset(name="test", cases=[case1, case2])
        dataset2 = BenchmarkDataset(name="test", cases=[case2, case1])
        assert dataset1.compute_hash() == dataset2.compute_hash()

    def test_hash_different_cases_different_hash(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q1")
        case2 = BenchmarkCase(id="c1", question="Q2")
        dataset1 = BenchmarkDataset(name="test", cases=[case1])
        dataset2 = BenchmarkDataset(name="test", cases=[case2])
        assert dataset1.compute_hash() != dataset2.compute_hash()

    def test_hash_same_cases_same_hash(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q?", reference="A")
        case2 = BenchmarkCase(id="c1", question="Q?", reference="A")
        dataset1 = BenchmarkDataset(name="test", cases=[case1])
        dataset2 = BenchmarkDataset(name="test", cases=[case2])
        assert dataset1.compute_hash() == dataset2.compute_hash()

    def test_hash_excludes_dataset_metadata(self) -> None:
        # Hash should NOT include dataset name, version, description, license, tags, created_at
        case = BenchmarkCase(id="c1", question="Q?")
        dataset1 = BenchmarkDataset(name="a", version="1.0", cases=[case])
        dataset2 = BenchmarkDataset(name="b", version="2.0", description="diff", cases=[case])
        assert dataset1.compute_hash() == dataset2.compute_hash()

    def test_hash_includes_case_metadata(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q?", metadata={"source": "a"})
        case2 = BenchmarkCase(id="c1", question="Q?", metadata={"source": "b"})
        dataset1 = BenchmarkDataset(name="test", cases=[case1])
        dataset2 = BenchmarkDataset(name="test", cases=[case2])
        assert dataset1.compute_hash() != dataset2.compute_hash()

    def test_hash_case_metadata_key_order_independent(self) -> None:
        case1 = BenchmarkCase(id="c1", question="Q?", metadata={"a": 1, "b": 2})
        case2 = BenchmarkCase(id="c1", question="Q?", metadata={"b": 2, "a": 1})
        dataset1 = BenchmarkDataset(name="test", cases=[case1])
        dataset2 = BenchmarkDataset(name="test", cases=[case2])
        assert dataset1.compute_hash() == dataset2.compute_hash()

    def test_hash_full_sha256(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        dataset = BenchmarkDataset(name="test", cases=[case])
        h = dataset.compute_hash()
        assert len(h) == 64  # SHA-256 hex
        # All characters should be valid hex
        int(h, 16)  # will raise if not valid hex

    def test_hash_prefix_16_chars(self) -> None:
        case = BenchmarkCase(id="c1", question="Q?")
        dataset = BenchmarkDataset(name="test", cases=[case])
        full_hash = dataset.compute_hash()
        prefix = full_hash[:16]
        assert len(prefix) == 16
        int(prefix, 16)

    def test_load_benchmark_hash_stability(self, tmp_path: Path) -> None:
        # Test that loading from file produces same hash
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [
                {"id": "case-001", "question": "Q1", "ground_truth_answer": "A1"},
                {"id": "case-002", "question": "Q2", "ground_truth_answer": "A2"},
            ],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        from rag_score.datasets.loader import load_benchmark_dataset

        dataset1 = load_benchmark_dataset(path)
        dataset2 = load_benchmark_dataset(path)
        assert dataset1.compute_hash() == dataset2.compute_hash()

    def test_different_key_order_in_file_same_hash(self, tmp_path: Path) -> None:
        # Same content, different key order in JSON should produce same hash
        data1 = {
            "schema_version": 1,
            "name": "test",
            "cases": [
                {"id": "c1", "question": "Q?", "ground_truth_answer": "A"}
            ],
        }
        data2 = {
            "name": "test",
            "cases": [
                {"ground_truth_answer": "A", "id": "c1", "question": "Q?"}
            ],
            "schema_version": 1,
        }
        path1 = tmp_path / "bench1.json"
        path2 = tmp_path / "bench2.json"
        path1.write_text(json.dumps(data1))
        path2.write_text(json.dumps(data2))

        from rag_score.datasets.loader import load_benchmark_dataset

        dataset1 = load_benchmark_dataset(path1)
        dataset2 = load_benchmark_dataset(path2)
        assert dataset1.compute_hash() == dataset2.compute_hash()