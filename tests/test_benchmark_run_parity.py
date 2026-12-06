"""Run parity tests: legacy format vs benchmark format produce identical scores.

These tests verify that `rageval run` produces the same results whether the
dataset is loaded from a legacy JSON list or from a benchmark format file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_score.core.dataset import load_dataset
from rag_score.core.runner import RunConfig, run_evaluation
from rag_score.core.types import RetrievedChunk, TestCase
from rag_score.metrics.retrieval import PrecisionAtK, RecallAtK


class FakeRetriever:
    """Fake retriever that returns fixed doc IDs for testing."""

    def __init__(self, doc_ids: list[str]) -> None:
        self._doc_ids = doc_ids

    async def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        return [RetrievedChunk(doc_id=doc_id, text=f"content for {doc_id}") for doc_id in self._doc_ids[:top_k]]


class FakeGenerator:
    """Fake generator that returns fixed answer."""

    async def generate(self, query: str, contexts: list[str]) -> str:
        return "generated answer"


@pytest.fixture
def sample_test_cases() -> list[TestCase]:
    return [
        TestCase(
            test_case_id="tc-1",
            dataset_name="test",
            question="What is A?",
            ground_truth_answer="A is 1",
            expected_doc_ids=["doc-1", "doc-2"],
            difficulty_category="easy",
        ),
        TestCase(
            test_case_id="tc-2",
            dataset_name="test",
            question="What is B?",
            ground_truth_answer="B is 2",
            expected_doc_ids=["doc-3"],
            difficulty_category="medium",
        ),
        TestCase(
            test_case_id="tc-3",
            dataset_name="test",
            question="What is C?",
            ground_truth_answer="C is 3",
            expected_doc_ids=["doc-1", "doc-3"],
            difficulty_category="hard",
        ),
    ]


@pytest.fixture
def legacy_json_path(tmp_path: Path, sample_test_cases: list[TestCase]) -> Path:
    """Create a legacy format JSON file."""
    data = [tc.model_dump(mode="json") for tc in sample_test_cases]
    path = tmp_path / "legacy_test_set.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def benchmark_json_path(tmp_path: Path, sample_test_cases: list[TestCase]) -> Path:
    """Create a benchmark format JSON file."""
    from rag_score.datasets.converters import convert_test_case_to_benchmark_case
    from rag_score.datasets.models import BenchmarkDataset

    bench_cases = [convert_test_case_to_benchmark_case(tc) for tc in sample_test_cases]
    dataset = BenchmarkDataset(name="parity_test", version="1.0.0", cases=bench_cases)

    from rag_score.datasets.saver import save_benchmark_dataset
    path = tmp_path / "benchmark_test_set.json"
    save_benchmark_dataset(dataset, path)
    return path


async def _run_evaluation(test_cases: list[TestCase], retriever_docs: list[str]) -> dict[str, float]:
    """Run evaluation and return metric summary."""
    retriever = FakeRetriever(retriever_docs)
    generator = FakeGenerator()
    metrics = [PrecisionAtK(k=1), RecallAtK(k=1)]
    config = RunConfig(run_id="parity-test", project_name="test", top_k=1, max_concurrency=2)

    report = await run_evaluation(test_cases, retriever, generator, metrics, config)
    summary = {}
    for score in report.scores:
        summary[score.metric_name] = score.score_value
    return summary


class TestRunParity:
    @pytest.mark.asyncio
    async def test_legacy_vs_benchmark_same_results(
        self,
        legacy_json_path: Path,
        benchmark_json_path: Path,
        sample_test_cases: list[TestCase],
    ) -> None:
        """Loading from legacy JSON and benchmark JSON should produce identical scores."""
        # Load from legacy format
        legacy_cases = load_dataset(legacy_json_path)

        # Load from benchmark format
        benchmark_cases = load_dataset(benchmark_json_path)

        # Both should have same number of cases
        assert len(legacy_cases) == len(benchmark_cases) == 3

        # Both should have same content
        for lc, bc in zip(legacy_cases, benchmark_cases):
            assert lc.test_case_id == bc.test_case_id
            assert lc.question == bc.question
            assert lc.ground_truth_answer == bc.ground_truth_answer
            assert lc.expected_doc_ids == bc.expected_doc_ids
            assert lc.difficulty_category == bc.difficulty_category

        # Run evaluation on both
        retriever_docs = ["doc-1", "doc-2", "doc-3"]
        legacy_summary = await _run_evaluation(legacy_cases, retriever_docs)
        benchmark_summary = await _run_evaluation(benchmark_cases, retriever_docs)

        # Scores should be identical
        assert legacy_summary == benchmark_summary

    @pytest.mark.asyncio
    async def test_legacy_vs_benchmark_preserves_metadata(
        self,
        legacy_json_path: Path,
        benchmark_json_path: Path,
    ) -> None:
        """Both formats should preserve test_case_id, expected_doc_ids, difficulty_category."""
        legacy_cases = load_dataset(legacy_json_path)
        benchmark_cases = load_dataset(benchmark_json_path)

        for lc, bc in zip(legacy_cases, benchmark_cases):
            assert lc.test_case_id == bc.test_case_id
            assert lc.expected_doc_ids == bc.expected_doc_ids
            assert lc.difficulty_category == bc.difficulty_category

    @pytest.mark.asyncio
    async def test_benchmark_format_with_extra_metadata(
        self,
        tmp_path: Path,
    ) -> None:
        """Benchmark format with extra metadata in cases should load correctly."""
        from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset
        from rag_score.datasets.saver import save_benchmark_dataset

        cases = [
            BenchmarkCase(
                id="c1",
                question="Q1?",
                reference="A1",
                expected_doc_ids=["d1"],
                relevant_context=["passage 1"],
                difficulty_category="easy",
                metadata={"custom": "value", "query_type": "standard"},
            )
        ]
        dataset = BenchmarkDataset(name="test", cases=cases)
        path = tmp_path / "bench_extra.json"
        save_benchmark_dataset(dataset, path)

        loaded = load_dataset(path)
        assert len(loaded) == 1
        assert loaded[0].test_case_id == "c1"
        assert loaded[0].question == "Q1?"
        assert loaded[0].ground_truth_answer == "A1"
        assert loaded[0].expected_doc_ids == ["d1"]
        assert loaded[0].difficulty_category == "easy"
        # metadata should include custom fields
        assert loaded[0].metadata.get("custom") == "value"
        assert loaded[0].metadata.get("query_type") == "standard"

    @pytest.mark.asyncio
    async def test_synthesize_output_via_load_dataset(self, tmp_path: Path) -> None:
        """Synthesize output format should also work through load_dataset."""
        synthesize_data = [
            {
                "test_case_id": "syn-1",
                "dataset_name": "synth_ds",
                "question": "Synth Q?",
                "ground_truth_answer": "Synth A",
                "expected_doc_ids": ["syn-d1"],
                "difficulty_category": "standard",
                "metadata": {"query_type": "standard"},
            }
        ]
        path = tmp_path / "synth.json"
        path.write_text(json.dumps(synthesize_data))

        loaded = load_dataset(path)
        assert len(loaded) == 1
        assert loaded[0].test_case_id == "syn-1"
        assert loaded[0].dataset_name == "synth_ds"
        assert loaded[0].question == "Synth Q?"
        assert loaded[0].ground_truth_answer == "Synth A"
        assert loaded[0].expected_doc_ids == ["syn-d1"]
        assert loaded[0].difficulty_category == "standard"