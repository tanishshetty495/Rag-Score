"""Tests for experiment tracking models and helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from rag_score.core.runner import RunReport
from rag_score.core.types import EvalResult, MetricScore, TestCase
from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset
from rag_score.experiments.helpers import (
    _compute_aggregates,
    _compute_latency_percentiles,
    _compute_performance,
    build_run_record,
)
from rag_score.experiments.models import (
    AggregateInfo,
    DatasetInfo,
    EnvironmentInfo,
    JudgeInfo,
    MetricInfo,
    PerformanceInfo,
    RunRecord,
)


class TestRunRecordValidation:
    """Tests for RunRecord validation."""

    def test_valid_run_record(self):
        """A valid RunRecord should be accepted."""
        record = RunRecord(
            schema_version=1,
            run_id="20261207-143022-a1b2",
            project_name="test-project",
            created_at=datetime.now(timezone.utc),
            status="completed",
            duration_seconds=10.5,
            environment=EnvironmentInfo(
                rag_score_version="0.13.0",
                python_version="3.11.9",
                platform="Linux-5.15.0",
                git_commit="abc123",
            ),
            dataset=DatasetInfo(
                name="test-dataset",
                version="1.0.0",
                case_count=10,
                content_hash="a1b2c3d4e5f6",
                path="test.json",
                inferred=False,
            ),
            config_snapshot={},
            metrics=[],
            aggregates={},
            performance=PerformanceInfo(),
        )
        assert record.run_id == "20261207-143022-a1b2"
        assert record.status == "completed"

    def test_run_id_validation_path_separator(self):
        """Run ID with path separator should be rejected."""
        with pytest.raises(ValueError, match="path separators"):
            RunRecord(
                run_id="a/b",
                project_name="test",
                created_at=datetime.now(timezone.utc),
                status="completed",
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0",
                    python_version="3.11.9",
                    platform="Linux",
                ),
                dataset=DatasetInfo(
                    name="test", version="1.0", case_count=1,
                    content_hash="x", path="test.json"
                ),
                config_snapshot={},
                metrics=[],
                aggregates={},
                performance=PerformanceInfo(),
            )

    def test_run_id_validation_directory_traversal(self):
        """Run ID with '..' should be rejected."""
        with pytest.raises(ValueError, match="'..'"):
            RunRecord(
                run_id="a..b",
                project_name="test",
                created_at=datetime.now(timezone.utc),
                status="completed",
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0",
                    python_version="3.11.9",
                    platform="Linux",
                ),
                dataset=DatasetInfo(
                    name="test", version="1.0", case_count=1,
                    content_hash="x", path="test.json"
                ),
                config_snapshot={},
                metrics=[],
                aggregates={},
                performance=PerformanceInfo(),
            )

    def test_run_id_validation_windows_reserved(self):
        """Run ID with Windows reserved name should be rejected."""
        for reserved in ["con", "prn", "aux", "nul", "com1", "lpt1"]:
            with pytest.raises(ValueError, match="reserved name"):
                RunRecord(
                    run_id=reserved,
                    project_name="test",
                    created_at=datetime.now(timezone.utc),
                    status="completed",
                    environment=EnvironmentInfo(
                        rag_score_version="0.13.0",
                        python_version="3.11.9",
                        platform="Linux",
                    ),
                    dataset=DatasetInfo(
                        name="test", version="1.0", case_count=1,
                        content_hash="x", path="test.json"
                    ),
                    config_snapshot={},
                    metrics=[],
                    aggregates={},
                    performance=PerformanceInfo(),
                )

    def test_run_id_validation_colon(self):
        """Run ID with colon should be rejected."""
        with pytest.raises(ValueError, match="must not contain"):
            RunRecord(
                run_id="a:b",
                project_name="test",
                created_at=datetime.now(timezone.utc),
                status="completed",
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0",
                    python_version="3.11.9",
                    platform="Linux",
                ),
                dataset=DatasetInfo(
                    name="test", version="1.0", case_count=1,
                    content_hash="x", path="test.json"
                ),
                config_snapshot={},
                metrics=[],
                aggregates={},
                performance=PerformanceInfo(),
            )

    def test_run_id_validation_length(self):
        """Run ID exceeding 100 chars should be rejected."""
        long_id = "a" * 101
        with pytest.raises(ValueError, match="100 characters"):
            RunRecord(
                run_id=long_id,
                project_name="test",
                created_at=datetime.now(timezone.utc),
                status="completed",
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0",
                    python_version="3.11.9",
                    platform="Linux",
                ),
                dataset=DatasetInfo(
                    name="test", version="1.0", case_count=1,
                    content_hash="x", path="test.json"
                ),
                config_snapshot={},
                metrics=[],
                aggregates={},
                performance=PerformanceInfo(),
            )

    def test_run_id_validation_invalid_chars(self):
        """Run ID with invalid characters should be rejected."""
        with pytest.raises(ValueError, match="may only contain"):
            RunRecord(
                run_id="a b",  # space not allowed
                project_name="test",
                created_at=datetime.now(timezone.utc),
                status="completed",
                environment=EnvironmentInfo(
                    rag_score_version="0.13.0",
                    python_version="3.11.9",
                    platform="Linux",
                ),
                dataset=DatasetInfo(
                    name="test", version="1.0", case_count=1,
                    content_hash="x", path="test.json"
                ),
                config_snapshot={},
                metrics=[],
                aggregates={},
                performance=PerformanceInfo(),
            )

    def test_json_round_trip(self):
        """RunRecord should serialize and deserialize correctly."""
        record = RunRecord(
            schema_version=1,
            run_id="20261207-143022-a1b2",
            project_name="test-project",
            created_at=datetime(2026, 12, 7, 14, 30, 22, tzinfo=timezone.utc),
            status="completed",
            duration_seconds=10.5,
            environment=EnvironmentInfo(
                rag_score_version="0.13.0",
                python_version="3.11.9",
                platform="Linux-5.15.0",
                git_commit="abc123",
            ),
            dataset=DatasetInfo(
                name="test-dataset",
                version="1.0.0",
                case_count=10,
                content_hash="a1b2c3d4e5f6",
                path="test.json",
                inferred=False,
            ),
            config_snapshot={"key": "value"},
            metrics=[MetricInfo(name="precision_at_5", parameters={"k": 5})],
            judge_info=JudgeInfo(provider="openai", model="gpt-4o-mini"),
            seed=42,
            aggregates={
                "precision_at_5": AggregateInfo(mean=0.8, scored_count=10, error_count=0)
            },
            performance=PerformanceInfo(
                latency_mean_ms=100.0,
                latency_p50_ms=95.0,
                latency_p95_ms=150.0,
                total_tokens=1000,
                total_tokens_estimated=True,
                total_cost_usd=0.001,
                total_cost_estimated=True,
                total_retries=0,
            ),
            notes="test notes",
            tags=["tag1", "tag2"],
        )

        # Serialize
        json_str = record.model_dump_json(indent=2)
        # Deserialize
        loaded = RunRecord.model_validate_json(json_str)

        assert loaded.run_id == record.run_id
        assert loaded.project_name == record.project_name
        assert loaded.status == record.status
        assert loaded.duration_seconds == record.duration_seconds
        assert loaded.environment.rag_score_version == record.environment.rag_score_version
        assert loaded.dataset.name == record.dataset.name
        assert loaded.config_snapshot == record.config_snapshot
        assert loaded.metrics[0].name == record.metrics[0].name
        assert loaded.judge_info.provider == record.judge_info.provider
        assert loaded.seed == record.seed
        assert loaded.aggregates["precision_at_5"].mean == 0.8
        assert loaded.performance.latency_mean_ms == 100.0
        assert loaded.notes == record.notes
        assert loaded.tags == record.tags


class TestComputeAggregates:
    """Tests for the _compute_aggregates helper."""

    def test_compute_aggregates_basic(self):
        """Test basic aggregate computation."""
        test_cases = [
            TestCase(question="q1", test_case_id="tc1", dataset_name="demo"),
            TestCase(question="q2", test_case_id="tc2", dataset_name="demo"),
            TestCase(question="q3", test_case_id="tc3", dataset_name="demo"),
        ]

        results = [
            EvalResult(run_id="run1", test_case_id="tc1", generated_answer="a1"),
            EvalResult(run_id="run1", test_case_id="tc2", generated_answer="a2", error="failed"),
            EvalResult(run_id="run1", test_case_id="tc3", generated_answer="a3"),
        ]

        scores = [
            MetricScore(evaluation_id=results[0].evaluation_id, metric_name="precision", score_value=0.8),
            MetricScore(evaluation_id=results[0].evaluation_id, metric_name="recall", score_value=0.6),
            MetricScore(evaluation_id=results[2].evaluation_id, metric_name="precision", score_value=0.9),
            MetricScore(evaluation_id=results[2].evaluation_id, metric_name="recall", score_value=0.7),
        ]

        report = RunReport(run_id="run1", results=results, scores=scores)
        aggregates = _compute_aggregates(report, test_cases)

        # precision: (0.8 + 0.9) / 2 = 0.85, scored=2, errors=1
        assert aggregates["precision"].mean == pytest.approx(0.85)
        assert aggregates["precision"].scored_count == 2
        assert aggregates["precision"].error_count == 1

        # recall: (0.6 + 0.7) / 2 = 0.65, scored=2, errors=1
        assert aggregates["recall"].mean == pytest.approx(0.65)
        assert aggregates["recall"].scored_count == 2
        assert aggregates["recall"].error_count == 1

    def test_compute_aggregates_all_errors(self):
        """Test aggregates when all cases errored."""
        test_cases = [
            TestCase(question="q1", test_case_id="tc1", dataset_name="demo"),
        ]

        results = [
            EvalResult(run_id="run1", test_case_id="tc1", error="failed"),
        ]

        report = RunReport(run_id="run1", results=results, scores=[])
        aggregates = _compute_aggregates(report, test_cases)

        assert aggregates == {}


class TestComputeLatencyPercentiles:
    """Tests for the _compute_latency_percentiles helper."""

    def test_empty_list(self):
        """Empty list should return None for all."""
        mean, p50, p95 = _compute_latency_percentiles([])
        assert mean is None
        assert p50 is None
        assert p95 is None

    def test_single_value(self):
        """Single value: mean=p50=p95=value."""
        mean, p50, p95 = _compute_latency_percentiles([100.0])
        assert mean == 100.0
        assert p50 == 100.0
        assert p95 == 100.0

    def test_multiple_values(self):
        """Test with multiple values (nearest-rank method)."""
        # 5 values: indices 0,1,2,3,4
        # p50: index = int(0.5 * 5) = 2 -> value at index 2
        # p95: index = int(0.95 * 5) = 4 -> value at index 4
        values = [100.0, 200.0, 300.0, 400.0, 500.0]
        mean, p50, p95 = _compute_latency_percentiles(values)

        assert mean == 300.0
        assert p50 == 300.0  # index 2
        assert p95 == 500.0  # index 4

    def test_even_count(self):
        """Test with even number of values."""
        # 4 values: indices 0,1,2,3
        # p50: index = int(0.5 * 4) = 2 -> value at index 2
        # p95: index = int(0.95 * 4) = 3 -> value at index 3
        values = [100.0, 200.0, 300.0, 400.0]
        mean, p50, p95 = _compute_latency_percentiles(values)

        assert mean == 250.0
        assert p50 == 300.0  # index 2
        assert p95 == 400.0  # index 3


class TestComputePerformance:
    """Tests for the _compute_performance helper."""

    def test_no_telemetry(self):
        """When telemetry disabled, tokens and cost should be None."""
        results = [
            EvalResult(
                run_id="run1", test_case_id="tc1",
                retrieval_latency_ms=100.0, generation_latency_ms=200.0,
                total_tokens=None, estimated_cost_usd=None
            ),
            EvalResult(
                run_id="run1", test_case_id="tc2",
                retrieval_latency_ms=150.0, generation_latency_ms=250.0,
                total_tokens=None, estimated_cost_usd=None
            ),
        ]
        report = RunReport(run_id="run1", results=results, scores=[])
        perf = _compute_performance(report, telemetry_enabled=False)

        # Latencies: 300, 400. Nearest-rank: p50=index 1=400, p95=index 1=400
        assert perf.latency_mean_ms == pytest.approx(350.0)  # (300 + 400) / 2
        assert perf.latency_p50_ms == 400.0
        assert perf.latency_p95_ms == 400.0
        assert perf.total_tokens is None
        assert perf.total_tokens_estimated is False
        assert perf.total_cost_usd is None
        assert perf.total_cost_estimated is False

    def test_with_telemetry(self):
        """When telemetry enabled, tokens and cost should be aggregated."""
        results = [
            EvalResult(
                run_id="run1", test_case_id="tc1",
                retrieval_latency_ms=100.0, generation_latency_ms=200.0,
                total_tokens=1000, estimated_cost_usd=0.001
            ),
            EvalResult(
                run_id="run1", test_case_id="tc2",
                retrieval_latency_ms=150.0, generation_latency_ms=250.0,
                total_tokens=2000, estimated_cost_usd=0.002
            ),
        ]
        report = RunReport(run_id="run1", results=results, scores=[])
        perf = _compute_performance(report, telemetry_enabled=True)

        assert perf.total_tokens == 3000
        assert perf.total_tokens_estimated is True
        assert perf.total_cost_usd == pytest.approx(0.003)
        assert perf.total_cost_estimated is True

    def test_errored_cases_excluded(self):
        """Errored cases should be excluded from latency and telemetry."""
        results = [
            EvalResult(
                run_id="run1", test_case_id="tc1",
                retrieval_latency_ms=100.0, generation_latency_ms=200.0,
                total_tokens=1000, estimated_cost_usd=0.001
            ),
            EvalResult(
                run_id="run1", test_case_id="tc2",
                error="failed",
                total_tokens=2000, estimated_cost_usd=0.002
            ),
        ]
        report = RunReport(run_id="run1", results=results, scores=[])
        perf = _compute_performance(report, telemetry_enabled=True)

        assert perf.latency_mean_ms == 300.0  # only first case
        assert perf.total_tokens == 1000  # only first case
        assert perf.total_cost_usd == pytest.approx(0.001)


class TestDatasetHash:
    """Tests for dataset hash computation."""

    def test_benchmark_dataset_hash(self):
        """BenchmarkDataset.compute_hash should be deterministic."""
        dataset = BenchmarkDataset(
            name="test",
            version="1.0.0",
            cases=[
                BenchmarkCase(id="case1", question="Q1", reference="A1"),
                BenchmarkCase(id="case2", question="Q2", reference="A2"),
            ],
        )
        hash1 = dataset.compute_hash()
        hash2 = dataset.compute_hash()
        assert hash1 == hash2
        assert len(hash1) == 64  # SHA-256 hex

    def test_benchmark_dataset_hash_order_independent(self):
        """Hash should be independent of case order."""
        dataset1 = BenchmarkDataset(
            name="test",
            version="1.0.0",
            cases=[
                BenchmarkCase(id="case1", question="Q1", reference="A1"),
                BenchmarkCase(id="case2", question="Q2", reference="A2"),
            ],
        )
        dataset2 = BenchmarkDataset(
            name="test",
            version="1.0.0",
            cases=[
                BenchmarkCase(id="case2", question="Q2", reference="A2"),
                BenchmarkCase(id="case1", question="Q1", reference="A1"),
            ],
        )
        assert dataset1.compute_hash() == dataset2.compute_hash()


class TestBuildRunRecord:
    """Tests for build_run_record helper."""

    def test_build_run_record_basic(self):
        """Test building a basic RunRecord."""
        test_cases = [
            TestCase(question="Q1", test_case_id="tc1", dataset_name="demo"),
        ]

        results = [
            EvalResult(
                run_id="run1", test_case_id="tc1",
                retrieval_latency_ms=100.0, generation_latency_ms=200.0,
                generated_answer="Answer", total_tokens=1000, estimated_cost_usd=0.001
            ),
        ]

        scores = [
            MetricScore(evaluation_id=results[0].evaluation_id, metric_name="precision", score_value=0.8),
        ]

        report = RunReport(run_id="run1", results=results, scores=scores)

        from rag_score.core.runner import RunConfig
        from rag_score.telemetry import TelemetryConfig

        run_config = RunConfig(
            run_id="run1",
            project_name="test-project",
            telemetry=TelemetryConfig(model_name="gpt-4o-mini"),
        )

        class FakeMetric:
            name = "precision"
            k = 5

        class FakeJudge:
            provider = "openai"
            model = "gpt-4o-mini"

        raw_config = {
            "dataset": "test.json",
            "retriever": "mod:fn",
            "generator": "mod:fn",
            "metrics": ["precision"],
            "telemetry": {"model": "gpt-4o-mini"},
            "judge": {"provider": "openai", "model": "gpt-4o-mini", "api_key": "sk-secret"},
        }

        start_time = datetime(2026, 12, 7, 14, 30, 0, tzinfo=timezone.utc)
        end_time = datetime(2026, 12, 7, 14, 30, 45, tzinfo=timezone.utc)

        record = build_run_record(
            report=report,
            run_config=run_config,
            test_cases=test_cases,
            dataset=test_cases,  # legacy list
            dataset_path="test.json",
            metrics=[FakeMetric()],
            judge=FakeJudge(),
            raw_config=raw_config,
            start_time=start_time,
            end_time=end_time,
            status="completed",
            notes="test run",
            tags=["test"],
        )

        assert record.run_id == "run1"
        assert record.project_name == "test-project"
        assert record.status == "completed"
        assert record.duration_seconds == 45.0
        assert record.dataset.inferred is True
        assert record.dataset.name == "test"  # filename stem
        assert record.dataset.version == "0.0.0"
        assert record.config_snapshot["judge"]["api_key"] == "***REDACTED***"
        assert record.aggregates["precision"].mean == pytest.approx(0.8)
        assert record.performance.total_tokens == 1000
        assert record.performance.total_cost_usd == pytest.approx(0.001)
        assert record.notes == "test run"
        assert record.tags == ["test"]

    def test_build_run_record_failed(self):
        """Test building a failed RunRecord."""
        from rag_score.core.runner import RunConfig

        run_config = RunConfig(run_id="run1", project_name="test")
        report = RunReport(run_id="run1", results=[], scores=[])

        start_time = datetime(2026, 12, 7, 14, 30, 0, tzinfo=timezone.utc)
        end_time = datetime(2026, 12, 7, 14, 30, 10, tzinfo=timezone.utc)

        # Use key long enough to match pattern (sk- + 20 chars)
        record = build_run_record(
            report=report,
            run_config=run_config,
            test_cases=[],
            dataset=[],
            dataset_path="test.json",
            metrics=[],
            judge=None,
            raw_config={},
            start_time=start_time,
            end_time=end_time,
            status="failed",
            error_message="Connection timeout: sk-1234567890abcdef1234",
        )

        assert record.status == "failed"
        assert record.config_snapshot["_run_error"] == "Connection timeout: ***REDACTED***"


class TestBenchmarkDatasetHash:
    """Tests for BenchmarkDataset content hash."""

    def test_hash_matches_canonical(self):
        """Hash should match canonical JSON of cases sorted by id."""
        import hashlib

        cases = [
            BenchmarkCase(id="b", question="Q2", reference="A2"),
            BenchmarkCase(id="a", question="Q1", reference="A1"),
        ]

        # Manual canonical computation
        sorted_cases = sorted(cases, key=lambda c: c.id)
        case_hashes = []
        for case in sorted_cases:
            canonical = case.model_dump(
                mode="json", by_alias=True, exclude_none=True, exclude={"metadata"}
            )
            if case.metadata:
                canonical["metadata"] = dict(sorted(case.metadata.items()))
            case_hashes.append(canonical)

        expected = hashlib.sha256(
            json.dumps(case_hashes, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()

        dataset = BenchmarkDataset(name="test", version="1.0", cases=cases)
        assert dataset.compute_hash() == expected