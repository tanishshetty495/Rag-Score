"""
Unified evaluation data model — EvaluationCase.

This module defines the new Pydantic v2 EvaluationCase model that serves as the
canonical input for evaluation. It is designed to be forward-compatible,
round-trip safe, and interoperable with the existing TestCase type.

Experimental: This API is new in v0.12+ and may change.
"""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rag_score.core.types import EvalResult, TestCase


class EvaluationCase(BaseModel):
    """
    A single evaluation case — the canonical input for the evaluation engine.

    This model unifies RAG and agent evaluation inputs. For RAG:
    - `question` is the query
    - `contexts` are the retrieved passages (filled after retrieval)
    - `answer` is the generated response (filled after generation)
    - `reference` is the ground truth answer (alias for `ground_truth_answer`)
    - `expected_doc_ids` are the known relevant document IDs for retrieval metrics

    For agent evaluation:
    - `task` can be used instead of/in addition to `question`
    - `contexts` can hold the trajectory/tool calls
    - `expected_tool_sequence` etc. are stored in `metadata`

    The model uses aliases so that both roadmap names (e.g., `reference`)
    and existing names (e.g., `ground_truth_answer`) work for loading.
    Unknown fields are preserved in `metadata` for forward compatibility.

    Attributes:
        id: Unique identifier for this evaluation case.
        question: The input question or query (RAG primary field).
        task: Optional task description (agent primary field, alias-compatible with question).
        contexts: Retrieved text passages (populated after retrieval).
        answer: Generated answer (populated after generation).
        reference: Ground truth answer (roadmap name, alias for ground_truth_answer).
        ground_truth_answer: Ground truth answer (existing name, alias for reference).
        expected_doc_ids: Document IDs considered relevant for retrieval metrics.
        difficulty_category: Optional difficulty/category label (e.g., "easy", "multi-hop").
        metadata: Arbitrary additional data; unknown fields from deserialization are stored here.
        schema_version: Schema version for forward compatibility.
    """

    model_config = ConfigDict(
        populate_by_name=True,  # Allow both alias and field name for initialization
        extra="allow",  # Preserve unknown fields in __pydantic_extra__
        ser_json_timedelta="iso8601",
        ser_json_bytes="base64",
    )

    # Core identifiers
    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        min_length=1,
        description="Unique identifier for this evaluation case",
    )

    # Input fields — aliases enable both roadmap and existing names
    question: str | None = Field(
        default=None,
        description="The input question or query (RAG primary field)",
    )
    task: str | None = Field(
        default=None,
        description="Task description for agent evaluation (alias-compatible with question)",
    )

    # Output fields — populated during evaluation
    contexts: list[str] = Field(
        default_factory=list,
        description="Retrieved text passages (populated after retrieval)",
    )
    answer: str | None = Field(
        default=None,
        description="Generated answer (populated after generation)",
    )

    # Ground truth — both names supported via aliases
    reference: str | None = Field(
        default=None,
        validation_alias="reference",
        serialization_alias="reference",
        description="Ground truth answer (roadmap name)",
    )
    ground_truth_answer: str | None = Field(
        default=None,
        validation_alias="ground_truth_answer",
        serialization_alias="ground_truth_answer",
        description="Ground truth answer (existing name)",
    )

    # Retrieval-specific
    expected_doc_ids: list[str] = Field(
        default_factory=list,
        description="Document IDs considered relevant for retrieval metrics",
    )

    # Categorization
    difficulty_category: str | None = Field(
        default=None,
        description="Optional difficulty/category label (e.g., 'easy', 'multi-hop')",
    )

    # Extensibility — unknown fields preserved here
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary additional data; unknown fields from deserialization are stored here",
    )

    # Schema version for forward compatibility
    schema_version: int = Field(
        default=1,
        description="Schema version for forward compatibility",
    )

    # ---------------------------------------------------------------------
    # Validators
    # ---------------------------------------------------------------------

    @model_validator(mode="after")
    def _validate_question_or_task(self) -> EvaluationCase:
        """At least one of question or task must be provided."""
        if not self.question and not self.task:
            raise ValueError("At least one of 'question' or 'task' must be provided")
        return self

    @field_validator("id")
    @classmethod
    def _validate_id_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field 'id' must not be empty")
        return v.strip()

    @field_validator("contexts", mode="before")
    @classmethod
    def _normalize_contexts(cls, v: Any) -> list[str]:
        """Ensure contexts is always a list of strings."""
        if v is None:
            return []
        if isinstance(v, list):
            return [str(item) for item in v]
        return [str(v)]

    @field_validator("expected_doc_ids", mode="before")
    @classmethod
    def _normalize_expected_doc_ids(cls, v: Any) -> list[str]:
        """Ensure expected_doc_ids is always a list of strings."""
        if v is None:
            return []
        if isinstance(v, list):
            return [str(item) for item in v]
        return [str(v)]

    @field_validator("reference", "ground_truth_answer", mode="before")
    @classmethod
    def _normalize_ground_truth(cls, v: Any) -> str | None:
        """Normalize ground truth to string or None."""
        if v is None:
            return None
        return str(v)

    @model_validator(mode="after")
    def _sync_ground_truth_aliases(self) -> EvaluationCase:
        """Keep reference and ground_truth_answer in sync."""
        # If one is set and the other isn't, copy the value
        if self.reference is not None and self.ground_truth_answer is None:
            self.ground_truth_answer = self.reference
        elif self.ground_truth_answer is not None and self.reference is None:
            self.reference = self.ground_truth_answer
        # If both are set and different, reference takes precedence (roadmap name)
        elif (
            self.reference is not None
            and self.ground_truth_answer is not None
            and self.reference != self.ground_truth_answer
        ):
            self.ground_truth_answer = self.reference
        return self

    @model_validator(mode="after")
    def _collect_extra_fields(self) -> EvaluationCase:
        """Collect any extra fields from __pydantic_extra__ into metadata."""
        if self.__pydantic_extra__:
            for key, value in self.__pydantic_extra__.items():
                if key not in self.metadata:
                    self.metadata[key] = value
        return self

    # ---------------------------------------------------------------------
    # Conversion helpers (to/from existing TestCase)
    # ---------------------------------------------------------------------

    def to_test_case(self) -> TestCase:
        """
        Convert to the existing TestCase type (from rag_score.core.types).

        This preserves all data by storing EvaluationCase-specific fields
        (contexts, answer, reference) in metadata where TestCase doesn't
        have corresponding fields.
        """
        # Prepare metadata with EvaluationCase-specific fields
        metadata = {
            **self.metadata,
            "contexts": self.contexts,
            "answer": self.answer,
        }

        return TestCase(
            test_case_id=self.id,
            dataset_name=self.metadata.get("dataset_name", "default"),
            question=self.question or self.task or "",
            ground_truth_answer=self.reference,
            expected_doc_ids=self.expected_doc_ids,
            difficulty_category=self.difficulty_category,
            metadata=metadata,
        )

    @classmethod
    def from_test_case(cls, test_case: TestCase) -> EvaluationCase:
        """
        Create an EvaluationCase from the existing TestCase type.

        TestCase fields are mapped to EvaluationCase fields. Fields that
        don't exist in TestCase (contexts, answer) are left as defaults
        and will be populated during evaluation.
        """
        # Extract TestCase-specific fields from metadata if present
        metadata = {**test_case.metadata}

        # Build the EvaluationCase - store dataset_name in metadata
        return cls(
            id=test_case.test_case_id,
            question=test_case.question,
            task=metadata.pop("task", None),
            contexts=metadata.pop("contexts", []),
            answer=metadata.pop("answer", None),
            reference=test_case.ground_truth_answer,
            expected_doc_ids=list(test_case.expected_doc_ids),
            difficulty_category=test_case.difficulty_category,
            metadata={
                **metadata,
                "dataset_name": test_case.dataset_name,
            },
        )

    @classmethod
    def from_test_case_and_eval_result(
        cls, test_case: TestCase, eval_result: EvalResult
    ) -> EvaluationCase:
        """
        Create an EvaluationCase from a TestCase and an EvalResult.

        This is the proper way to create an EvaluationCase for scoring with
        the new metrics after running retrieval and generation. It populates
        the contexts, answer, and metadata (including retrieved_doc_ids and
        retrieved_scores) from the EvalResult.

        Args:
            test_case: The original TestCase with question and expected_doc_ids
            eval_result: The EvalResult containing retrieved_context and generated_answer

        Returns:
            EvaluationCase ready for scoring with new metrics
        """
        # Extract doc_ids and scores from retrieved chunks
        retrieved_doc_ids = []
        retrieved_scores = []
        contexts = []

        for chunk in eval_result.retrieved_context:
            contexts.append(chunk.text)
            retrieved_doc_ids.append(chunk.doc_id)
            retrieved_scores.append(chunk.score)

        # Build metadata with retrieved_doc_ids and retrieved_scores
        metadata = {
            **test_case.metadata,
            "dataset_name": test_case.dataset_name,
            "retrieved_doc_ids": retrieved_doc_ids,
            "retrieved_scores": retrieved_scores,
            "retrieval_latency_ms": eval_result.retrieval_latency_ms,
            "generation_latency_ms": eval_result.generation_latency_ms,
            "total_tokens": eval_result.total_tokens,
            "estimated_cost_usd": eval_result.estimated_cost_usd,
            "error": eval_result.error,
        }

        return cls(
            id=test_case.test_case_id,
            question=test_case.question,
            contexts=contexts,
            answer=eval_result.generated_answer,
            reference=test_case.ground_truth_answer,
            expected_doc_ids=list(test_case.expected_doc_ids),
            difficulty_category=test_case.difficulty_category,
            metadata=metadata,
        )

    # ---------------------------------------------------------------------
    # Serialization helpers
    # ---------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """
        Convert to a dictionary with deterministic key order for stable JSON.

        Uses model_dump with by_alias=True to include both alias names
        in the output for maximum compatibility.
        """
        return self.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=False,
            exclude_unset=False,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationCase:
        """Create an EvaluationCase from a dictionary."""
        return cls.model_validate(data)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to JSON with deterministic key order."""
        return self.model_dump_json(by_alias=True, **kwargs)

    @classmethod
    def from_json(cls, json_str: str) -> EvaluationCase:
        """Deserialize from JSON."""
        return cls.model_validate_json(json_str)