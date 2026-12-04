"""Unified evaluation data model — MetricResult and EvaluationResult.

This module defines the new Pydantic v2 models for evaluation outputs.
They are designed to be forward-compatible, round-trip safe, and
interoperable with the existing EvalResult and MetricScore types.

Experimental: This API is new in v0.12+ and may change.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rag_score.core.types import EvalResult, MetricScore, RetrievedChunk

if TYPE_CHECKING:
    from rag_score.core.case import EvaluationCase


class MetricResult(BaseModel):
    """One metric's verdict on an EvaluationResult.

    This model unifies the metric score representation. It covers everything
    MetricScore carries today and adds optional fields for future extensibility:
    - `passed`: Whether the metric passed a threshold (for gate/benchmark use)
    - `reasoning`: Human-readable explanation (alias for judge_reasoning)
    - `metadata`: Arbitrary additional data
    - `error`: Error message if metric computation failed

    Attributes:
        metric_name: Name of the metric (e.g., "faithfulness", "precision_at_5").
        score: The numeric score (0.0-1.0 typically, but not enforced).
        passed: Optional boolean indicating if the score meets a threshold.
        reasoning: Human-readable explanation from the judge/metric.
        judge_reasoning: Alias for reasoning (existing name).
        metadata: Arbitrary additional data for extensibility.
        error: Error message if metric computation failed.
        schema_version: Schema version for forward compatibility.

    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="allow",
        ser_json_timedelta="iso8601",
        ser_json_bytes="base64",
    )

    metric_name: str = Field(..., min_length=1, description="Name of the metric")
    score: float | None = Field(
        default=None,
        validation_alias="score",
        serialization_alias="score",
        description="The numeric score (None if metric failed or was skipped)",
    )
    # Alias for old format: score_value -> score
    score_value: float | None = Field(
        default=None,
        validation_alias="score_value",
        exclude=True,
        description="Alias for old format (score_value -> score)",
    )
    passed: bool | None = Field(
        default=None,
        description="Whether the score meets a threshold (for gate/benchmark use)",
    )
    reasoning: str | None = Field(
        default=None,
        validation_alias="reasoning",
        serialization_alias="reasoning",
        description="Human-readable explanation (roadmap name)",
    )
    judge_reasoning: str | None = Field(
        default=None,
        validation_alias="judge_reasoning",
        serialization_alias="judge_reasoning",
        description="Human-readable explanation (existing name)",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary additional data for extensibility",
    )
    error: str | None = Field(
        default=None,
        description="Error message if metric computation failed",
    )
    schema_version: int = Field(
        default=1,
        description="Schema version for forward compatibility",
    )

    # ---------------------------------------------------------------------
    # Validators
    # ---------------------------------------------------------------------

    @field_validator("metric_name")
    @classmethod
    def _validate_metric_name_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field 'metric_name' must not be empty")
        return v.strip()

    @field_validator("score")
    @classmethod
    def _validate_score_range(cls, v: float | None) -> float | None:
        """Validate score is in a reasonable range if provided."""
        if v is not None and not isinstance(v, (int, float)):
            raise ValueError("Field 'score' must be a number")
        # Allow any float but warn for out-of-range in docs
        # We don't enforce 0-1 because some metrics may use different scales
        return v

    @field_validator("reasoning", "judge_reasoning", mode="before")
    @classmethod
    def _normalize_reasoning(cls, v: Any) -> str | None:
        if v is None:
            return None
        return str(v)

    @model_validator(mode="after")
    def _sync_reasoning_aliases(self) -> MetricResult:
        """Keep reasoning and judge_reasoning in sync."""
        if self.reasoning is not None and self.judge_reasoning is None:
            self.judge_reasoning = self.reasoning
        elif self.judge_reasoning is not None and self.reasoning is None:
            self.reasoning = self.judge_reasoning
        elif (
            self.reasoning is not None
            and self.judge_reasoning is not None
            and self.reasoning != self.judge_reasoning
        ):
            self.judge_reasoning = self.reasoning
        return self

    @model_validator(mode="after")
    def _sync_score_value(self) -> MetricResult:
        """Sync score_value alias with score in both directions."""
        if self.score_value is not None and self.score is None:
            self.score = self.score_value
        elif self.score is not None and self.score_value is None:
            self.score_value = self.score
        return self

    @model_validator(mode="after")
    def _collect_extra_fields(self) -> MetricResult:
        """Collect any extra fields from __pydantic_extra__ into metadata."""
        if self.__pydantic_extra__:
            for key, value in self.__pydantic_extra__.items():
                if key not in self.metadata:
                    self.metadata[key] = value
        return self

    # ---------------------------------------------------------------------
    # Conversion helpers (to/from existing MetricScore)
    # ---------------------------------------------------------------------

    def to_metric_score(self, evaluation_id: str) -> MetricScore:
        """Convert to the existing MetricScore type (from rag_score.core.types).

        Requires an evaluation_id since MetricScore needs it but MetricResult
        doesn't store it (it's stored on the parent EvaluationResult).
        """
        return MetricScore(
            evaluation_id=evaluation_id,
            metric_name=self.metric_name,
            score_value=self.score if self.score is not None else 0.0,
            judge_reasoning=self.judge_reasoning,
        )

    @classmethod
    def from_metric_score(cls, metric_score: MetricScore) -> MetricResult:
        """Create a MetricResult from the existing MetricScore type."""
        return cls(
            metric_name=metric_score.metric_name,
            score=metric_score.score_value,
            judge_reasoning=metric_score.judge_reasoning,
        )

    # ---------------------------------------------------------------------
    # Serialization helpers
    # ---------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary with deterministic key order."""
        return self.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=False,
            exclude_unset=False,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricResult:
        """Create a MetricResult from a dictionary."""
        return cls.model_validate(data)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to JSON with deterministic key order."""
        return self.model_dump_json(by_alias=True, **kwargs)

    @classmethod
    def from_json(cls, json_str: str) -> MetricResult:
        """Deserialize from JSON."""
        return cls.model_validate_json(json_str)


class EvaluationResult(BaseModel):
    """The complete result of evaluating one EvaluationCase.

    This model unifies the evaluation output representation. It covers everything
    EvalResult carries today and adds:
    - Direct reference to the case (for self-contained results)
    - List of metric results
    - Combined latency fields
    - Timestamps
    - Error handling

    Attributes:
        case_id: ID of the EvaluationCase this result belongs to.
        case: The full EvaluationCase (optional, for self-contained results).
        retrieved_chunks: Retrieved chunks with doc_id, text, and score.
        generated_answer: The generated answer.
        metric_results: List of MetricResult for each metric.
        retrieval_latency_ms: Time spent on retrieval.
        generation_latency_ms: Time spent on generation.
        total_latency_ms: Combined latency (computed if both parts present).
        total_tokens: Total tokens used (prompt + completion).
        estimated_cost_usd: Estimated cost in USD.
        error: Error message if evaluation failed.
        run_id: ID of the evaluation run this belongs to.
        created_at: Timestamp when this result was created.
        schema_version: Schema version for forward compatibility.

    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="allow",
        ser_json_timedelta="iso8601",
        ser_json_bytes="base64",
    )

    # Identity
    case_id: str = Field(
        ...,
        min_length=1,
        validation_alias="case_id",
        serialization_alias="case_id",
        description="ID of the EvaluationCase",
    )
    # Alias for old format: test_case_id -> case_id
    test_case_id: str | None = Field(
        default=None,
        validation_alias="test_case_id",
        exclude=True,  # Don't serialize this alias
        description="Alias for old format (test_case_id -> case_id)",
    )

    @model_validator(mode="before")
    @classmethod
    def _map_old_format_fields(cls, data: Any) -> Any:
        """Map old format field names to new ones before validation."""
        if isinstance(data, dict):
            # Map test_case_id -> case_id
            if "test_case_id" in data and "case_id" not in data:
                data = {**data, "case_id": data["test_case_id"]}
            # Map evaluation_id -> run_id (for backwards compat)
            if "evaluation_id" in data and "run_id" not in data:
                data = {**data, "run_id": data["evaluation_id"]}
            # Map retrieved_context -> retrieved_chunks
            if "retrieved_context" in data and "retrieved_chunks" not in data:
                data = {**data, "retrieved_chunks": data["retrieved_context"]}
        return data

    case: EvaluationCase | None = Field(
        default=None,
        description="The full EvaluationCase (optional, for self-contained results)",
    )

    # Retrieved context
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Retrieved chunks with doc_id, text, and score",
    )

    # Generated output
    generated_answer: str | None = Field(
        default=None,
        description="The generated answer",
    )

    # Metric results
    metric_results: list[MetricResult] = Field(
        default_factory=list,
        description="List of MetricResult for each metric",
    )

    # Latency
    retrieval_latency_ms: float | None = Field(
        default=None,
        ge=0,
        description="Time spent on retrieval in milliseconds",
    )
    generation_latency_ms: float | None = Field(
        default=None,
        ge=0,
        description="Time spent on generation in milliseconds",
    )
    total_latency_ms: float | None = Field(
        default=None,
        ge=0,
        description="Combined latency in milliseconds (computed if both parts present)",
    )

    # Telemetry
    total_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Total tokens used (prompt + completion)",
    )
    estimated_cost_usd: float | None = Field(
        default=None,
        ge=0,
        description="Estimated cost in USD",
    )

    # Error handling
    error: str | None = Field(
        default=None,
        description="Error message if evaluation failed",
    )

    # Run context
    run_id: str | None = Field(
        default=None,
        description="ID of the evaluation run this belongs to",
    )

    # Timestamp
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when this result was created",
    )

    # Schema version
    schema_version: int = Field(
        default=1,
        description="Schema version for forward compatibility",
    )

    # ---------------------------------------------------------------------
    # Validators
    # ---------------------------------------------------------------------

    @field_validator("case_id")
    @classmethod
    def _validate_case_id_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field 'case_id' must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def _sync_test_case_id(self) -> EvaluationResult:
        """Sync test_case_id alias to case_id."""
        if self.test_case_id is not None and (not self.case_id or self.case_id == ""):
            self.case_id = self.test_case_id
        return self

    @field_validator("retrieved_chunks", mode="before")
    @classmethod
    def _normalize_retrieved_chunks(cls, v: Any) -> list[RetrievedChunk]:
        """Ensure retrieved_chunks is a list of RetrievedChunk."""
        if v is None:
            return []
        if isinstance(v, list):
            result = []
            for item in v:
                if isinstance(item, RetrievedChunk):
                    result.append(item)
                elif isinstance(item, dict):
                    result.append(RetrievedChunk(**item))
                else:
                    raise TypeError(f"Expected RetrievedChunk or dict, got {type(item)}")
            return result
        raise TypeError(f"Expected list, got {type(v)}")

    @field_validator("metric_results", mode="before")
    @classmethod
    def _normalize_metric_results(cls, v: Any) -> list[MetricResult]:
        """Ensure metric_results is a list of MetricResult."""
        if v is None:
            return []
        if isinstance(v, list):
            result = []
            for item in v:
                if isinstance(item, MetricResult):
                    result.append(item)
                elif isinstance(item, dict):
                    result.append(MetricResult(**item))
                else:
                    raise TypeError(f"Expected MetricResult or dict, got {type(item)}")
            return result
        raise TypeError(f"Expected list, got {type(v)}")

    @model_validator(mode="after")
    def _compute_total_latency(self) -> EvaluationResult:
        """Compute total_latency_ms if both parts are present and total not set."""
        if (
            self.total_latency_ms is None
            and self.retrieval_latency_ms is not None
            and self.generation_latency_ms is not None
        ):
            self.total_latency_ms = self.retrieval_latency_ms + self.generation_latency_ms
        return self

    @model_validator(mode="after")
    def _validate_latency_non_negative(self) -> EvaluationResult:
        """Ensure latency fields are non-negative."""
        for field_name in ["retrieval_latency_ms", "generation_latency_ms", "total_latency_ms"]:
            value = getattr(self, field_name)
            if value is not None and value < 0:
                raise ValueError(f"Field '{field_name}' must be non-negative")
        return self

    @model_validator(mode="after")
    def _validate_tokens_non_negative(self) -> EvaluationResult:
        """Ensure token count is non-negative."""
        if self.total_tokens is not None and self.total_tokens < 0:
            raise ValueError("Field 'total_tokens' must be non-negative")
        return self

    @model_validator(mode="after")
    def _validate_cost_non_negative(self) -> EvaluationResult:
        """Ensure cost is non-negative."""
        if self.estimated_cost_usd is not None and self.estimated_cost_usd < 0:
            raise ValueError("Field 'estimated_cost_usd' must be non-negative")
        return self

    @model_validator(mode="after")
    def _collect_extra_fields(self) -> EvaluationResult:
        """Collect any extra fields from __pydantic_extra__ into metadata."""
        # Note: We don't have a metadata field on EvaluationResult itself,
        # but we could add one if needed. For now, extra fields are just preserved
        # in __pydantic_extra__ and will be included in serialization.
        return self

    # ---------------------------------------------------------------------
    # Conversion helpers (to/from existing EvalResult)
    # ---------------------------------------------------------------------

    def to_eval_result(self) -> EvalResult:
        """Convert to the existing EvalResult type (from rag_score.core.types).

        Note: run_id is required by EvalResult but optional here.
        We use the run_id from this result or a placeholder.
        """
        return EvalResult(
            run_id=self.run_id or "",
            test_case_id=self.case_id,
            retrieved_context=self.retrieved_chunks,
            generated_answer=self.generated_answer,
            retrieval_latency_ms=self.retrieval_latency_ms,
            generation_latency_ms=self.generation_latency_ms,
            total_tokens=self.total_tokens,
            estimated_cost_usd=self.estimated_cost_usd,
            error=self.error,
        )

    @classmethod
    def from_eval_result(cls, eval_result: EvalResult) -> EvaluationResult:
        """Create an EvaluationResult from the existing EvalResult type.
        """
        return cls(
            case_id=eval_result.test_case_id,
            retrieved_chunks=list(eval_result.retrieved_context),
            generated_answer=eval_result.generated_answer,
            retrieval_latency_ms=eval_result.retrieval_latency_ms,
            generation_latency_ms=eval_result.generation_latency_ms,
            total_tokens=eval_result.total_tokens,
            estimated_cost_usd=eval_result.estimated_cost_usd,
            error=eval_result.error,
            run_id=eval_result.run_id,
        )

    # ---------------------------------------------------------------------
    # Serialization helpers
    # ---------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary with deterministic key order."""
        return self.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=False,
            exclude_unset=False,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationResult:
        """Create an EvaluationResult from a dictionary."""
        return cls.model_validate(data)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to JSON with deterministic key order."""
        return self.model_dump_json(by_alias=True, **kwargs)

    @classmethod
    def from_json(cls, json_str: str) -> EvaluationResult:
        """Deserialize from JSON."""
        return cls.model_validate_json(json_str)


# Re-export for convenience
__all__ = ["EvaluationResult", "MetricResult"]

# Resolve forward references - must be called after EvaluationCase is defined
# This is needed because EvaluationResult has a forward reference to EvaluationCase
try:
    from rag_score.core.case import EvaluationCase

    EvaluationResult.model_rebuild()
except ImportError:
    pass  # EvaluationCase not available yet