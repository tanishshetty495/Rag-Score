"""
Core data structures and evaluation pipeline for rag-score.
"""

from __future__ import annotations

# New unified evaluation data models (Experimental)
from rag_score.core.case import EvaluationCase
from rag_score.core.dataset import load_dataset
from rag_score.core.result import EvaluationResult, MetricResult
from rag_score.core.runner import RunConfig, run_evaluation
from rag_score.core.types import (
    DimRun,
    DimTestCase,
    EvalResult,
    FactEvaluation,
    FactMetricScore,
    TestCase,
)

__all__ = [
    "DimRun",
    "DimTestCase",
    "EvalResult",
    "EvaluationCase",
    "EvaluationResult",
    "FactEvaluation",
    "FactMetricScore",
    "MetricResult",
    "RunConfig",
    "TestCase",
    "load_dataset",
    "run_evaluation",
]
