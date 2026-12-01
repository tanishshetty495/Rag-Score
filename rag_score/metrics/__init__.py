"""
Metrics for RAG evaluation.
"""

from __future__ import annotations

from rag_score.agentic.metrics.tool_call_order import ToolCallOrderCorrectness
from rag_score.agentic.metrics.tool_selection_precision import ToolSelectionPrecision
from rag_score.agentic.metrics.tool_selection_recall import ToolSelectionRecall
from rag_score.core.metric import _registry, register_metric, register_metric_metadata_only
from rag_score.metrics.generation.answer_relevance import AnswerRelevance
from rag_score.metrics.generation.context_carry_over import ContextCarryOver
from rag_score.metrics.generation.context_precision import ContextPrecision
from rag_score.metrics.generation.faithfulness import Faithfulness
from rag_score.metrics.generation.local_answer_relevance import (
    LocalSemanticAnswerRelevance,
)
from rag_score.metrics.generation.local_faithfulness import (
    LocalSemanticFaithfulness,
)
from rag_score.metrics.retrieval.context_coverage import ContextCoverage
from rag_score.metrics.retrieval.hit_rate_at_k import HitRateAtK
from rag_score.metrics.retrieval.mrr import MRR
from rag_score.metrics.retrieval.ndcg import NDCG
from rag_score.metrics.retrieval.precision_at_k import PrecisionAtK
from rag_score.metrics.retrieval.recall_at_k import RecallAtK

# Register existing metrics with the new registry
# Metadata (kind, requires_*, description, parameters) is extracted from class attributes
# Aliases provide backward compatibility for renamed metrics
register_metric(Faithfulness)
register_metric(AnswerRelevance)
register_metric(ContextPrecision)
register_metric(ContextCarryOver)
register_metric(LocalSemanticFaithfulness, aliases=("local_semantic_faithfulness",))
register_metric(LocalSemanticAnswerRelevance, aliases=("local_semantic_answer_relevance",))
register_metric(PrecisionAtK)
register_metric(RecallAtK)
register_metric(MRR)
register_metric(NDCG)
register_metric(HitRateAtK)
register_metric(ContextCoverage)

# Register agentic trajectory metrics (metadata-only: different interface TrajectoryMetric)
register_metric_metadata_only(
    "tool_selection_recall",
    kind="agentic",
    description="Tool selection recall — of the expected tools, fraction that were actually called.",
)
register_metric_metadata_only(
    "tool_selection_precision",
    kind="agentic",
    description="Tool selection precision — of the tools actually called, fraction that were expected.",
)
register_metric_metadata_only(
    "tool_call_order_correctness",
    kind="agentic",
    description="Tool call order correctness — whether expected tools were called in the correct relative order (subsequence).",
)

# Register parameterized metric prefixes for backward compatibility
# These allow "precision_at_5" -> PrecisionAtK(k=5), etc.
_registry.register_parametric_prefix("precision_at_", "precision_at_k")
_registry.register_parametric_prefix("recall_at_", "recall_at_k")
_registry.register_parametric_prefix("ndcg_at_", "ndcg_at_k")
_registry.register_parametric_prefix("hit_rate_at_", "hit_rate_at_k")

__all__ = [
    "MRR",
    "NDCG",
    "AnswerRelevance",
    "ContextCarryOver",
    "ContextCoverage",
    "ContextPrecision",
    "Faithfulness",
    "HitRateAtK",
    "LocalSemanticAnswerRelevance",
    "LocalSemanticFaithfulness",
    "PrecisionAtK",
    "RecallAtK",
    "ToolCallOrderCorrectness",
    "ToolSelectionPrecision",
    "ToolSelectionRecall",
]