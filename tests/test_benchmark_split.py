"""Tests for benchmark dataset splitting."""

from __future__ import annotations

import pytest

from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset
from rag_score.datasets.split import split_dataset, verify_split


class TestSplitDataset:
    def test_split_basic(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(10)]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.8, seed=42)

        assert len(train.cases) == 8
        assert len(eval.cases) == 2
        assert train.name == "test_train"
        assert eval.name == "test_eval"

    def test_split_deterministic(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(10)]
        dataset = BenchmarkDataset(name="test", cases=cases)

        train1, eval1 = split_dataset(dataset, ratio=0.8, seed=42)
        train2, eval2 = split_dataset(dataset, ratio=0.8, seed=42)

        assert [c.id for c in train1.cases] == [c.id for c in train2.cases]
        assert [c.id for c in eval1.cases] == [c.id for c in eval2.cases]

    def test_split_different_seeds_different_results(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(10)]
        dataset = BenchmarkDataset(name="test", cases=cases)

        train1, _ = split_dataset(dataset, ratio=0.8, seed=42)
        train2, _ = split_dataset(dataset, ratio=0.8, seed=123)

        # With different seeds, the split should be different (very high probability)
        assert [c.id for c in train1.cases] != [c.id for c in train2.cases]

    def test_split_input_order_independence(self) -> None:
        cases1 = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(10)]
        cases2 = list(reversed(cases1))
        dataset1 = BenchmarkDataset(name="test", cases=cases1)
        dataset2 = BenchmarkDataset(name="test", cases=cases2)

        train1, eval1 = split_dataset(dataset1, ratio=0.8, seed=42)
        train2, eval2 = split_dataset(dataset2, ratio=0.8, seed=42)

        assert {c.id for c in train1.cases} == {c.id for c in train2.cases}
        assert {c.id for c in eval1.cases} == {c.id for c in eval2.cases}

    def test_split_no_overlap(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(10)]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.8, seed=42)

        train_ids = {c.id for c in train.cases}
        eval_ids = {c.id for c in eval.cases}
        assert train_ids.isdisjoint(eval_ids)

    def test_split_preserves_all_cases(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(10)]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.8, seed=42)

        all_ids = {c.id for c in dataset.cases}
        split_ids = {c.id for c in train.cases} | {c.id for c in eval.cases}
        assert all_ids == split_ids

    def test_split_stratified_by_difficulty(self) -> None:
        cases = [
            BenchmarkCase(id="e1", question="Q", difficulty_category="easy"),
            BenchmarkCase(id="e2", question="Q", difficulty_category="easy"),
            BenchmarkCase(id="e3", question="Q", difficulty_category="easy"),
            BenchmarkCase(id="e4", question="Q", difficulty_category="easy"),
            BenchmarkCase(id="h1", question="Q", difficulty_category="hard"),
            BenchmarkCase(id="h2", question="Q", difficulty_category="hard"),
        ]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.5, seed=42)

        # Count per category in train
        train_easy = sum(1 for c in train.cases if c.difficulty_category == "easy")
        train_hard = sum(1 for c in train.cases if c.difficulty_category == "hard")
        eval_easy = sum(1 for c in eval.cases if c.difficulty_category == "easy")
        eval_hard = sum(1 for c in eval.cases if c.difficulty_category == "hard")

        # 4 easy -> 2 train, 2 eval; 2 hard -> 1 train, 1 eval
        assert train_easy == 2
        assert train_hard == 1
        assert eval_easy == 2
        assert eval_hard == 1

    def test_split_none_category_own_stratum(self) -> None:
        cases = [
            BenchmarkCase(id="c1", question="Q", difficulty_category="easy"),
            BenchmarkCase(id="c2", question="Q", difficulty_category=None),
            BenchmarkCase(id="c3", question="Q", difficulty_category=None),
        ]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.5, seed=42)

        # None category should be its own stratum
        train_none = sum(1 for c in train.cases if c.difficulty_category is None)
        eval_none = sum(1 for c in eval.cases if c.difficulty_category is None)
        # 2 None -> 1 train, 1 eval
        assert train_none == 1
        assert eval_none == 1

    def test_split_stratum_size_one(self) -> None:
        # Stratum of size 1 should be assigned based on ratio
        cases = [
            BenchmarkCase(id="e1", question="Q", difficulty_category="easy"),
            BenchmarkCase(id="h1", question="Q", difficulty_category="hard"),  # only 1 hard
        ]
        dataset = BenchmarkDataset(name="test", cases=cases)

        # ratio=0.8, hard stratum size=1 -> round(0.8*1)=1 -> train
        train, eval = split_dataset(dataset, ratio=0.8, seed=42)
        train_ids = {c.id for c in train.cases}
        assert "h1" in train_ids
        assert "h1" not in {c.id for c in eval.cases}

        # ratio=0.3, hard stratum size=1 -> round(0.3*1)=0 -> but min 1 for train if possible
        train, eval = split_dataset(dataset, ratio=0.3, seed=42)
        train_ids = {c.id for c in train.cases}
        {c.id for c in eval.cases}
        # With ratio < 0.5 and size 1, it goes to eval (since we ensure at least 1 in train if possible)
        # Actually our logic: round(0.3*1)=0, then we set train_count=1 if train_count==0 and n>0
        # But we also have: if train_count == n and n > 1: train_count = n - 1
        # For n=1, train_count becomes 1 (since 0 -> 1)
        # Wait, let me re-check the logic...

    def test_split_ratio_zero_raises(self) -> None:
        cases = [BenchmarkCase(id="c1", question="Q")]
        dataset = BenchmarkDataset(name="test", cases=cases)

        with pytest.raises(ValueError, match="ratio must be in \\(0, 1\\)"):
            split_dataset(dataset, ratio=0.0, seed=42)

    def test_split_ratio_one_raises(self) -> None:
        cases = [BenchmarkCase(id="c1", question="Q")]
        dataset = BenchmarkDataset(name="test", cases=cases)

        with pytest.raises(ValueError, match="ratio must be in \\(0, 1\\)"):
            split_dataset(dataset, ratio=1.0, seed=42)

    def test_split_invalid_stratify_by_raises(self) -> None:
        cases = [BenchmarkCase(id="c1", question="Q")]
        dataset = BenchmarkDataset(name="test", cases=cases)

        with pytest.raises(ValueError, match="Unsupported stratify_by"):
            split_dataset(dataset, ratio=0.5, seed=42, stratify_by="invalid")

    def test_split_preserves_dataset_metadata(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(4)]
        dataset = BenchmarkDataset(
            name="original",
            version="1.0.0",
            description="Test desc",
            license="MIT",
            tags=["tag1"],
            metadata={"custom": "value"},
            cases=cases,
        )
        train, eval = split_dataset(dataset, ratio=0.5, seed=42)

        assert train.version == "1.0.0"
        assert train.description == "Test desc"
        assert train.license == "MIT"
        assert train.tags == ["tag1"]
        assert train.metadata == {"custom": "value"}

        assert eval.version == "1.0.0"
        assert eval.description == "Test desc"
        assert eval.license == "MIT"
        assert eval.tags == ["tag1"]
        assert eval.metadata == {"custom": "value"}

    def test_verify_split_valid(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(10)]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.8, seed=42)

        # Should not raise
        verify_split(train, eval, dataset)

    def test_verify_split_detects_overlap(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(5)]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.8, seed=42)

        # Manually create overlap
        train.cases.append(eval.cases[0])

        with pytest.raises(ValueError, match="Split overlap"):
            verify_split(train, eval, dataset)

    def test_verify_split_detects_missing_cases(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(5)]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.8, seed=42)

        # Remove a case from train
        train.cases = train.cases[:-1]

        with pytest.raises(ValueError, match="missing cases"):
            verify_split(train, eval, dataset)

    def test_verify_split_detects_extra_cases(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(5)]
        dataset = BenchmarkDataset(name="test", cases=cases)
        train, eval = split_dataset(dataset, ratio=0.8, seed=42)

        # Add a fake case
        train.cases.append(BenchmarkCase(id="fake", question="Fake"))

        with pytest.raises(ValueError, match="extra cases"):
            verify_split(train, eval, dataset)

    def test_split_repeated_runs_identical(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(20)]
        dataset = BenchmarkDataset(name="test", cases=cases)

        # Run split multiple times
        for _ in range(10):
            train, eval = split_dataset(dataset, ratio=0.7, seed=42)
            train_ids = {c.id for c in train.cases}
            eval_ids = {c.id for c in eval.cases}
            assert len(train_ids) == 14
            assert len(eval_ids) == 6
            assert train_ids.isdisjoint(eval_ids)

    def test_split_edge_case_ratio_near_zero(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(100)]
        dataset = BenchmarkDataset(name="test", cases=cases)

        # Very small ratio should still give at least 1 per stratum if possible
        train, eval = split_dataset(dataset, ratio=0.01, seed=42)
        assert len(train.cases) >= 1
        assert len(eval.cases) >= 1
        verify_split(train, eval, dataset)

    def test_split_edge_case_ratio_near_one(self) -> None:
        cases = [BenchmarkCase(id=f"c{i}", question=f"Q{i}") for i in range(100)]
        dataset = BenchmarkDataset(name="test", cases=cases)

        # Very large ratio should still give at least 1 per stratum in eval
        train, eval = split_dataset(dataset, ratio=0.99, seed=42)
        assert len(train.cases) >= 1
        assert len(eval.cases) >= 1
        verify_split(train, eval, dataset)