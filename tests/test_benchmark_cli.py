"""Tests for benchmark dataset CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from rag_score.datasets.cli import benchmark_group


class TestBenchmarkValidate:
    def test_validate_valid_benchmark(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [{"id": "c1", "question": "Q?"}],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["validate", str(path)])

        assert result.exit_code == 0
        assert "Validation PASSED" in result.output

    def test_validate_invalid_benchmark_errors(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [{"id": "c1", "question": ""}],  # empty question
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["validate", str(path)])

        assert result.exit_code == 1
        assert "Validation FAILED" in result.output
        assert "question must be non-empty" in result.output

    def test_validate_legacy_list_with_warnings(self, tmp_path: Path) -> None:
        data = [{"question": "Q?"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["validate", str(path)])

        assert result.exit_code == 0  # warnings don't fail
        assert "Validation PASSED" in result.output

    def test_validate_strict_warnings_fail(self, tmp_path: Path) -> None:
        # legacy list produces a warning
        data = [{"question": "Q?"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["validate", str(path), "--strict"])

        assert result.exit_code == 1
        assert "Validation FAILED (strict)" in result.output

    def test_validate_unknown_difficulty_warning(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [{"id": "c1", "question": "Q?", "difficulty_category": "unknown_cat"}],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["validate", str(path)])

        assert result.exit_code == 0
        assert "unknown difficulty_category" in result.output


class TestBenchmarkInfo:
    def test_info_shows_basic_info(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "my_dataset",
            "version": "1.0.0",
            "description": "A test dataset",
            "license": "MIT",
            "tags": ["tag1", "tag2"],
            "cases": [
                {"id": "c1", "question": "Q1", "difficulty_category": "easy"},
                {"id": "c2", "question": "Q2", "difficulty_category": "hard"},
            ],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["info", str(path)])

        assert result.exit_code == 0
        assert "Name: my_dataset" in result.output
        assert "Version: 1.0.0" in result.output
        assert "Description: A test dataset" in result.output
        assert "License/Source: MIT" in result.output
        assert "Tags: tag1, tag2" in result.output
        assert "Cases: 2" in result.output
        assert "easy: 1" in result.output
        assert "hard: 1" in result.output
        assert "Hash (full):" in result.output
        assert "Hash (prefix):" in result.output

    def test_info_legacy_list(self, tmp_path: Path) -> None:
        data = [{"question": "Q1"}, {"question": "Q2"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["info", str(path)])

        assert result.exit_code == 0
        assert "Name: legacy" in result.output
        assert "Version: 0.0.0" in result.output
        assert "Cases: 2" in result.output


class TestBenchmarkSplit:
    def test_split_basic(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test_split",
            "cases": [{"id": f"c{i}", "question": f"Q{i}"} for i in range(10)],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["split", str(path), "--out-dir", str(tmp_path)])

        assert result.exit_code == 0
        assert "Train:" in result.output
        assert "Eval:" in result.output
        assert "test_split_train.json" in result.output
        assert "test_split_eval.json" in result.output

        train_path = tmp_path / "test_split_train.json"
        eval_path = tmp_path / "test_split_eval.json"
        assert train_path.exists()
        assert eval_path.exists()

        # Verify counts
        train_data = json.loads(train_path.read_text())
        eval_data = json.loads(eval_path.read_text())
        assert len(train_data["cases"]) == 8
        assert len(eval_data["cases"]) == 2

    def test_split_ratio(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [{"id": f"c{i}", "question": f"Q{i}"} for i in range(100)],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["split", str(path), "--ratio", "0.7", "--out-dir", str(tmp_path)])

        assert result.exit_code == 0

        train_path = tmp_path / "test_train.json"
        train_data = json.loads(train_path.read_text())
        assert len(train_data["cases"]) == 70

    def test_split_seed_deterministic(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [{"id": f"c{i}", "question": f"Q{i}"} for i in range(20)],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()

        # First split
        result1 = runner.invoke(benchmark_group, ["split", str(path), "--seed", "42", "--out-dir", str(tmp_path / "split1")])
        assert result1.exit_code == 0

        # Second split with same seed
        result2 = runner.invoke(benchmark_group, ["split", str(path), "--seed", "42", "--out-dir", str(tmp_path / "split2"), "--force"])
        assert result2.exit_code == 0

        train1 = json.loads((tmp_path / "split1" / "test_train.json").read_text())
        train2 = json.loads((tmp_path / "split2" / "test_train.json").read_text())

        assert [c["id"] for c in train1["cases"]] == [c["id"] for c in train2["cases"]]

    def test_split_refuses_overwrite_without_force(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [{"id": "c1", "question": "Q1"}, {"id": "c2", "question": "Q2"}],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        # First split
        result1 = runner.invoke(benchmark_group, ["split", str(path), "--out-dir", str(tmp_path)])
        assert result1.exit_code == 0

        # Second split without --force
        result2 = runner.invoke(benchmark_group, ["split", str(path), "--out-dir", str(tmp_path)])
        assert result2.exit_code != 0
        assert "Output exists" in result2.output

    def test_split_force_overwrites(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "test",
            "cases": [{"id": "c1", "question": "Q1"}, {"id": "c2", "question": "Q2"}],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()
        # First split
        result1 = runner.invoke(benchmark_group, ["split", str(path), "--out-dir", str(tmp_path)])
        assert result1.exit_code == 0

        # Second split with --force
        result2 = runner.invoke(benchmark_group, ["split", str(path), "--out-dir", str(tmp_path), "--force"])
        assert result2.exit_code == 0


class TestBenchmarkConvert:
    def test_convert_legacy_to_benchmark(self, tmp_path: Path) -> None:
        data = [
            {"question": "Q1", "ground_truth_answer": "A1", "expected_doc_ids": ["d1"]},
            {"question": "Q2"},
        ]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))
        out_path = tmp_path / "converted.json"

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["convert", str(path), "--out", str(out_path)])

        assert result.exit_code == 0
        assert "Converted:" in result.output
        assert out_path.exists()

        converted = json.loads(out_path.read_text())
        assert converted["schema_version"] == 1
        assert converted["name"] == "legacy"
        assert len(converted["cases"]) == 2
        assert converted["cases"][0]["id"] == "case-0000"
        assert converted["cases"][1]["id"] == "case-0001"

    def test_convert_refuses_overwrite_without_force(self, tmp_path: Path) -> None:
        data = [{"question": "Q?"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))
        out_path = tmp_path / "converted.json"
        out_path.write_text("{}")

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["convert", str(path), "--out", str(out_path)])

        assert result.exit_code != 0
        assert "Output exists" in result.output

    def test_convert_force_overwrites(self, tmp_path: Path) -> None:
        data = [{"question": "Q?"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))
        out_path = tmp_path / "converted.json"
        out_path.write_text("{}")

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["convert", str(path), "--out", str(out_path), "--force"])

        assert result.exit_code == 0
        assert out_path.exists()

    def test_convert_already_benchmark_warns(self, tmp_path: Path) -> None:
        data = {"schema_version": 1, "name": "test", "cases": [{"id": "c1", "question": "Q?"}]}
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))
        out_path = tmp_path / "converted.json"

        runner = CliRunner()
        result = runner.invoke(benchmark_group, ["convert", str(path), "--out", str(out_path)])

        assert result.exit_code == 0
        assert "already in benchmark format" in result.output


class TestBenchmarkCLIIntegration:
    def test_validate_then_split(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "name": "integration",
            "cases": [{"id": f"c{i}", "question": f"Q{i}", "difficulty_category": "easy"} for i in range(10)],
        }
        path = tmp_path / "bench.json"
        path.write_text(json.dumps(data))

        runner = CliRunner()

        # Validate
        result1 = runner.invoke(benchmark_group, ["validate", str(path)])
        assert result1.exit_code == 0

        # Split
        result2 = runner.invoke(benchmark_group, ["split", str(path), "--out-dir", str(tmp_path)])
        assert result2.exit_code == 0

        # Validate outputs
        result3 = runner.invoke(benchmark_group, ["validate", str(tmp_path / "integration_train.json")])
        assert result3.exit_code == 0

        result4 = runner.invoke(benchmark_group, ["validate", str(tmp_path / "integration_eval.json")])
        assert result4.exit_code == 0

    def test_convert_then_validate(self, tmp_path: Path) -> None:
        data = [{"question": "Q1"}, {"question": "Q2"}]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))
        out_path = tmp_path / "converted.json"

        runner = CliRunner()

        # Convert
        result1 = runner.invoke(benchmark_group, ["convert", str(path), "--out", str(out_path)])
        assert result1.exit_code == 0

        # Validate converted
        result2 = runner.invoke(benchmark_group, ["validate", str(out_path)])
        assert result2.exit_code == 0

    def test_info_after_convert(self, tmp_path: Path) -> None:
        data = [
            {"question": "Q1", "difficulty_category": "easy"},
            {"question": "Q2", "difficulty_category": "hard"},
        ]
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(data))
        out_path = tmp_path / "converted.json"

        runner = CliRunner()

        result1 = runner.invoke(benchmark_group, ["convert", str(path), "--out", str(out_path)])
        assert result1.exit_code == 0

        result2 = runner.invoke(benchmark_group, ["info", str(out_path)])
        assert result2.exit_code == 0
        assert "easy: 1" in result2.output
        assert "hard: 1" in result2.output