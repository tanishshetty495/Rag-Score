"""
Test that every public name from every public module can be imported.

This ensures that the public API is accessible and that no import errors
exist in the public modules.
"""

from __future__ import annotations

import pytest


def test_import_core_public_api():
    """Test imports from rag_score.core"""
    from rag_score.core import (
        DimRun,
        DimTestCase,
        EvalResult,
        EvaluationCase,
        EvaluationResult,
        FactEvaluation,
        FactMetricScore,
        MetricResult,
        RunConfig,
        TestCase,
        load_dataset,
        run_evaluation,
    )
    # Verify they're not None
    assert DimRun is not None
    assert DimTestCase is not None
    assert EvalResult is not None
    assert EvaluationCase is not None
    assert EvaluationResult is not None
    assert FactEvaluation is not None
    assert FactMetricScore is not None
    assert MetricResult is not None
    assert RunConfig is not None
    assert TestCase is not None
    assert load_dataset is not None
    assert run_evaluation is not None


def test_import_metrics_public_api():
    """Test imports from rag_score.metrics"""
    from rag_score.metrics import (
        MRR,
        NDCG,
        AnswerRelevance,
        ContextCarryOver,
        ContextCoverage,
        ContextPrecision,
        Faithfulness,
        HitRateAtK,
        LocalSemanticAnswerRelevance,
        LocalSemanticFaithfulness,
        PrecisionAtK,
        RecallAtK,
        ToolCallOrderCorrectness,
        ToolSelectionPrecision,
        ToolSelectionRecall,
    )
    assert MRR is not None
    assert NDCG is not None
    assert AnswerRelevance is not None
    assert ContextCarryOver is not None
    assert ContextCoverage is not None
    assert ContextPrecision is not None
    assert Faithfulness is not None
    assert HitRateAtK is not None
    assert LocalSemanticAnswerRelevance is not None
    assert LocalSemanticFaithfulness is not None
    assert PrecisionAtK is not None
    assert RecallAtK is not None
    assert ToolCallOrderCorrectness is not None
    assert ToolSelectionPrecision is not None
    assert ToolSelectionRecall is not None


def test_import_agentic_public_api():
    """Test imports from rag_score.agentic"""
    from rag_score.agentic import (
        ToolCallOrderCorrectness,
        ToolSelectionPrecision,
        ToolSelectionRecall,
        TrajectoryEvalResult,
        TrajectoryTestCase,
    )
    assert ToolCallOrderCorrectness is not None
    assert ToolSelectionPrecision is not None
    assert ToolSelectionRecall is not None
    assert TrajectoryEvalResult is not None
    assert TrajectoryTestCase is not None


def test_import_judges_public_api():
    """Test imports from rag_score.judges"""
    from rag_score.judges import (
        AnthropicJudge,
        JudgeVerdict,
        LLMJudge,
        LocalJudge,
        OpenAIJudge,
    )
    assert AnthropicJudge is not None
    assert JudgeVerdict is not None
    assert LLMJudge is not None
    assert LocalJudge is not None
    assert OpenAIJudge is not None


def test_import_export_public_api():
    """Test imports from rag_score.export"""
    from rag_score.export import (
        export_to_sqlite,
        full_report_dataframe,
        results_to_dataframe,
        scores_to_dataframe,
        scores_to_wide_dataframe,
    )
    assert export_to_sqlite is not None
    assert full_report_dataframe is not None
    assert results_to_dataframe is not None
    assert scores_to_dataframe is not None
    assert scores_to_wide_dataframe is not None


def test_import_report_public_api():
    """Test imports from rag_score.report"""
    from rag_score.report import generate_html_report
    assert generate_html_report is not None


def test_import_synthesize_public_api():
    """Test imports from rag_score.synthesize"""
    from rag_score.synthesize import synthesize_test_set
    assert synthesize_test_set is not None


def test_import_cache_public_api():
    """Test imports from rag_score.cache"""
    from rag_score.cache import (
        CacheConfig,
        FileCacheBackend,
        InMemoryCacheBackend,
        JudgeCache,
        get_cache_backend,
    )
    assert CacheConfig is not None
    assert FileCacheBackend is not None
    assert InMemoryCacheBackend is not None
    assert JudgeCache is not None
    assert get_cache_backend is not None


def test_import_telemetry_public_api():
    """Test imports from rag_score.telemetry"""
    from rag_score.telemetry import (
        TelemetryConfig,
        count_tokens,
        estimate_cost,
    )
    assert TelemetryConfig is not None
    assert count_tokens is not None
    assert estimate_cost is not None


def test_import_agentic_metrics_public_api():
    """Test imports from rag_score.agentic.metrics"""
    from rag_score.agentic.metrics import (
        ToolCallOrderCorrectness,
        ToolSelectionPrecision,
        ToolSelectionRecall,
    )
    assert ToolCallOrderCorrectness is not None
    assert ToolSelectionPrecision is not None
    assert ToolSelectionRecall is not None


def test_import_top_level_package():
    """Test imports from top-level rag_score package"""
    import rag_score

    # This should not raise
    assert rag_score.__version__ == "0.12.0"
    assert rag_score.__all__ is not None


def test_import_generation_metrics():
    """Test imports from rag_score.metrics.generation"""
    from rag_score.metrics.generation import (
        AnswerRelevance,
        ContextCarryOver,
        ContextPrecision,
        Faithfulness,
        LocalSemanticAnswerRelevance,
        LocalSemanticFaithfulness,
    )
    assert AnswerRelevance is not None
    assert ContextCarryOver is not None
    assert ContextPrecision is not None
    assert Faithfulness is not None
    assert LocalSemanticAnswerRelevance is not None
    assert LocalSemanticFaithfulness is not None


def test_import_retrieval_metrics():
    """Test imports from rag_score.metrics.retrieval"""
    from rag_score.metrics.retrieval import (
        MRR,
        NDCG,
        ContextCoverage,
        HitRateAtK,
        PrecisionAtK,
        RecallAtK,
    )
    assert ContextCoverage is not None
    assert HitRateAtK is not None
    assert MRR is not None
    assert NDCG is not None
    assert PrecisionAtK is not None
    assert RecallAtK is not None


def test_import_restored_generation_metrics():
    """Test imports from restored generation metrics (Experimental - were in v0.6.0-dev)"""
    from rag_score.metrics.generation.citation_completeness import CitationCompleteness
    from rag_score.metrics.generation.citation_correctness import CitationCorrectness
    from rag_score.metrics.generation.no_answer_abstention import NoAnswerAbstention

    assert CitationCompleteness is not None
    assert CitationCorrectness is not None
    assert NoAnswerAbstention is not None


def test_import_core_metric_registry():
    """Test imports from rag_score.core.metric"""
    from rag_score.core.metric import (
        Metric,
        MetricMetadata,
        MetricRegistry,
        get_metric,
        get_metric_metadata,
        list_metrics_with_metadata,
        register_metric,
        register_metric_metadata_only,
    )
    assert Metric is not None
    assert MetricMetadata is not None
    assert MetricRegistry is not None
    assert get_metric is not None
    assert get_metric_metadata is not None
    assert list_metrics_with_metadata is not None
    assert register_metric is not None
    assert register_metric_metadata_only is not None


def test_import_core_case():
    """Test imports from rag_score.core.case"""
    from rag_score.core.case import EvaluationCase
    assert EvaluationCase is not None


def test_import_core_result():
    """Test imports from rag_score.core.result"""
    from rag_score.core.result import EvaluationResult, MetricResult
    assert EvaluationResult is not None
    assert MetricResult is not None


def test_import_core_runner():
    """Test imports from rag_score.core.runner"""
    from rag_score.core.runner import RunConfig, run_evaluation
    assert RunConfig is not None
    assert run_evaluation is not None


def test_import_core_types():
    """Test imports from rag_score.core.types"""
    from rag_score.core.types import (
        DimRun,
        DimTestCase,
        EvalResult,
        FactEvaluation,
        FactMetricScore,
        MetricScore,
        RetrievedChunk,
        TestCase,
    )
    assert DimRun is not None
    assert DimTestCase is not None
    assert EvalResult is not None
    assert FactEvaluation is not None
    assert FactMetricScore is not None
    assert MetricScore is not None
    assert RetrievedChunk is not None
    assert TestCase is not None


def test_import_judges_base():
    """Test imports from rag_score.judges.base"""
    from rag_score.judges.base import JudgeVerdict, LLMJudge
    assert JudgeVerdict is not None
    assert LLMJudge is not None


def test_import_judges_openai():
    """Test imports from rag_score.judges.openai_judge"""
    from rag_score.judges.openai_judge import OpenAIJudge
    assert OpenAIJudge is not None


def test_import_judges_anthropic():
    """Test imports from rag_score.judges.anthropic_judge"""
    from rag_score.judges.anthropic_judge import AnthropicJudge
    assert AnthropicJudge is not None


def test_import_judges_local():
    """Test imports from rag_score.judges.local_judge"""
    from rag_score.judges.local_judge import LocalJudge
    assert LocalJudge is not None


def test_import_export_dataframe():
    """Test imports from rag_score.export.dataframe_export"""
    pytest.importorskip("pandas", reason="pandas optional dependency not installed")
    from rag_score.export.dataframe_export import (
        full_report_dataframe,
        results_to_dataframe,
        scores_to_dataframe,
        scores_to_wide_dataframe,
    )
    assert full_report_dataframe is not None
    assert results_to_dataframe is not None
    assert scores_to_dataframe is not None
    assert scores_to_wide_dataframe is not None


def test_import_export_sqlite():
    """Test imports from rag_score.export.sqlite_export"""
    from rag_score.export.sqlite_export import export_to_sqlite
    assert export_to_sqlite is not None


def test_import_report_html():
    """Test imports from rag_score.report.html_report"""
    pytest.importorskip("jinja2", reason="jinja2 optional dependency not installed")
    from rag_score.report.html_report import generate_html_report
    assert generate_html_report is not None


def test_import_synthesize_main():
    """Test imports from rag_score.synthesize (main functions)"""
    from rag_score.synthesize import (
        SynthesisReport,
        chunk_text,
        load_documents_from_dir,
        synthesize_test_set,
    )
    assert SynthesisReport is not None
    assert chunk_text is not None
    assert load_documents_from_dir is not None
    assert synthesize_test_set is not None


def test_import_adapters_base():
    """Test imports from rag_score.adapters.base"""
    from rag_score.adapters.base import (
        CallableGeneratorAdapter,
        CallableRetrieverAdapter,
        GeneratorAdapter,
        RetrieverAdapter,
    )
    assert CallableGeneratorAdapter is not None
    assert CallableRetrieverAdapter is not None
    assert GeneratorAdapter is not None
    assert RetrieverAdapter is not None


def test_import_adapters_langchain():
    """Test imports from rag_score.adapters.langchain_adapter"""
    from rag_score.adapters.langchain_adapter import (
        LangChainGeneratorAdapter,
        LangChainRetrieverAdapter,
    )
    assert LangChainGeneratorAdapter is not None
    assert LangChainRetrieverAdapter is not None


def test_import_adapters_llamaindex():
    """Test imports from rag_score.adapters.llamaindex_adapter"""
    from rag_score.adapters.llamaindex_adapter import (
        LlamaIndexGeneratorAdapter,
        LlamaIndexRetrieverAdapter,
    )
    assert LlamaIndexGeneratorAdapter is not None
    assert LlamaIndexRetrieverAdapter is not None


def test_import_agentic_adapters():
    """Test imports from rag_score.agentic.adapters"""
    from rag_score.agentic.adapters import AgentAdapter, CallableAgentAdapter
    assert AgentAdapter is not None
    assert CallableAgentAdapter is not None


def test_import_agentic_runner():
    """Test imports from rag_score.agentic.runner"""
    from rag_score.agentic.runner import TrajectoryRunConfig, run_trajectory_evaluation
    assert TrajectoryRunConfig is not None
    assert run_trajectory_evaluation is not None


def test_import_agentic_types():
    """Test imports from rag_score.agentic.types"""
    from rag_score.agentic.types import TrajectoryEvalResult, TrajectoryTestCase
    assert TrajectoryEvalResult is not None
    assert TrajectoryTestCase is not None


def test_import_agentic_metrics_base():
    """Test imports from rag_score.agentic.metrics_base"""
    from rag_score.agentic.metrics_base import TrajectoryMetric
    assert TrajectoryMetric is not None


def test_import_agentic_metric_modules():
    """Test imports from individual agentic metric modules"""
    from rag_score.agentic.metrics.tool_call_order import ToolCallOrderCorrectness
    from rag_score.agentic.metrics.tool_selection_precision import ToolSelectionPrecision
    from rag_score.agentic.metrics.tool_selection_recall import ToolSelectionRecall

    assert ToolCallOrderCorrectness is not None
    assert ToolSelectionPrecision is not None
    assert ToolSelectionRecall is not None


def test_import_cache_backends():
    """Test imports from rag_score.cache (backends)"""
    from rag_score.cache import (
        BaseCacheBackend,
        CacheConfig,
        FileCacheBackend,
        InMemoryCacheBackend,
        JudgeCache,
        get_cache_backend,
    )
    assert BaseCacheBackend is not None
    assert CacheConfig is not None
    assert FileCacheBackend is not None
    assert InMemoryCacheBackend is not None
    assert JudgeCache is not None
    assert get_cache_backend is not None