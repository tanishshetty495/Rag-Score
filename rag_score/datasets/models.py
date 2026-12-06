"""Benchmark dataset models (Pydantic v2).

Experimental: API may change without notice.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Documented set of known difficulty categories.
# Unknown values are allowed but will produce a validation warning.
KNOWN_DIFFICULTY_CATEGORIES = frozenset(
    {
        "standard",
        "adversarial",
        "multi_hop",
        "unanswerable",
        "easy",
        "medium",
        "hard",
    }
)


# Known fields for BenchmarkCase (used to detect unknown fields)
_BENCHMARK_CASE_KNOWN_FIELDS = {
    "id",
    "question",
    "ground_truth_answer",
    "reference",
    "expected_doc_ids",
    "relevant_context",
    "difficulty_category",
    "metadata",
}

# Known fields for BenchmarkDataset (used to detect unknown fields)
_BENCHMARK_DATASET_KNOWN_FIELDS = {
    "schema_version",
    "name",
    "version",
    "description",
    "created_at",
    "license",
    "tags",
    "metadata",
    "cases",
}


class BenchmarkCase(BaseModel):
    """A single test case in a benchmark dataset.

    Fields mirror the roadmap names (question, reference, expected_doc_ids, relevant_context)
    with aliases for existing names (ground_truth_answer).
    Extra fields are stored in metadata for forward compatibility.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="ignore",  # We handle extra fields manually in model_validator
        ser_json_bytes="utf8",
    )

    id: str = Field(..., description="Unique identifier for this case")
    question: str = Field(..., description="The question or task")
    reference: str | None = Field(
        default=None,
        validation_alias="ground_truth_answer",
        serialization_alias="ground_truth_answer",
        description="Expected answer (alias: ground_truth_answer)",
    )
    expected_doc_ids: list[str] = Field(
        default_factory=list,
        description="Expected document IDs for retrieval evaluation",
    )
    relevant_context: list[str] = Field(
        default_factory=list,
        description="Relevant passage texts for generation evaluation (e.g., faithfulness)",
    )
    difficulty_category: str | None = Field(
        default=None,
        description="Difficulty category (e.g., easy, medium, hard, standard, adversarial, multi_hop, unanswerable)",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional fields not in the core schema",
    )

    @model_validator(mode="before")
    @classmethod
    def collect_extra_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            known = _BENCHMARK_CASE_KNOWN_FIELDS
            extra = {k: v for k, v in data.items() if k not in known}
            if extra:
                existing_meta = data.get("metadata", {})
                if isinstance(existing_meta, dict):
                    data["metadata"] = {**extra, **existing_meta}
                else:
                    data["metadata"] = extra
        return data

    @field_validator("id")
    @classmethod
    def id_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("case id must be non-empty")
        return v

    @field_validator("question")
    @classmethod
    def question_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("question must be non-empty")
        return v

    @field_validator("expected_doc_ids")
    @classmethod
    def expected_doc_ids_strings(cls, v: list[str]) -> list[str]:
        for item in v:
            if not isinstance(item, str):
                raise TypeError("expected_doc_ids must be a list of strings")
        return v

    @field_validator("relevant_context")
    @classmethod
    def relevant_context_strings(cls, v: list[str]) -> list[str]:
        for item in v:
            if not isinstance(item, str):
                raise TypeError("relevant_context must be a list of strings")
        return v

    @field_validator("difficulty_category")
    @classmethod
    def validate_difficulty_category(cls, v: str | None) -> str | None:
        # Validation of known categories is done at the dataset level
        # to collect all warnings at once; here we just accept any string
        return v

    def compute_hash(self) -> str:
        """Compute SHA-256 hash of the canonical case representation.

        Covers: id, question, reference, expected_doc_ids, relevant_context, difficulty_category, metadata.
        Cases are sorted by id at the dataset level, so file order doesn't matter.
        """
        # Use the same canonical serialization as the dataset hash
        canonical = self.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=True,
            exclude={"metadata"},  # metadata handled separately for stability
        )
        # Add metadata with sorted keys
        if self.metadata:
            canonical["metadata"] = dict(sorted(self.metadata.items()))
        json_str = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(json_str.encode("utf-8")).hexdigest()


class BenchmarkDataset(BaseModel):
    """A versioned benchmark dataset containing multiple test cases."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="ignore",  # We handle extra fields manually in model_validator
        ser_json_bytes="utf8",
    )

    schema_version: int = Field(
        default=1,
        description="Dataset schema version (current: 1)",
    )
    name: str = Field(..., description="Dataset name")
    version: str = Field(default="0.0.0", description="Dataset version (e.g., 1.0.0)")
    description: str | None = Field(default=None, description="Dataset description")
    created_at: datetime | None = Field(default=None, description="Creation timestamp (ISO 8601)")
    license: str | None = Field(default=None, description="License or source attribution")
    tags: list[str] = Field(default_factory=list, description="Dataset tags")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional dataset-level fields not in the core schema",
    )
    cases: list[BenchmarkCase] = Field(default_factory=list, description="Test cases")

    @model_validator(mode="before")
    @classmethod
    def collect_extra_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            known = _BENCHMARK_DATASET_KNOWN_FIELDS
            extra = {k: v for k, v in data.items() if k not in known}
            if extra:
                existing_meta = data.get("metadata", {})
                if isinstance(existing_meta, dict):
                    data["metadata"] = {**extra, **existing_meta}
                else:
                    data["metadata"] = extra
        return data

    @field_validator("schema_version")
    @classmethod
    def validate_schema_version(cls, v: int) -> int:
        if v != 1:
            raise ValueError(f"unsupported schema_version: {v} (current is 1)")
        return v

    @field_validator("cases")
    @classmethod
    def validate_cases_not_empty(cls, v: list[BenchmarkCase]) -> list[BenchmarkCase]:
        if not v:
            raise ValueError("dataset must contain at least one case")
        return v

    def compute_hash(self) -> str:
        """Compute SHA-256 hash of the canonical dataset representation.

        Covers all case fields (id, question, reference, relevant_context,
        difficulty_category, metadata) with cases sorted by id.
        Dataset-level metadata (name, version, etc.) is NOT included.
        """
        # Sort cases by id for order independence
        sorted_cases = sorted(self.cases, key=lambda c: c.id)

        case_hashes = []
        for case in sorted_cases:
            canonical = case.model_dump(
                mode="json",
                by_alias=True,
                exclude_none=True,
                exclude={"metadata"},
            )
            if case.metadata:
                canonical["metadata"] = dict(sorted(case.metadata.items()))
            case_hashes.append(canonical)

        json_str = json.dumps(case_hashes, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(json_str.encode("utf-8")).hexdigest()

    def get_case_by_id(self, case_id: str) -> BenchmarkCase | None:
        """Find a case by its id."""
        for case in self.cases:
            if case.id == case_id:
                return case
        return None

    def get_difficulty_counts(self) -> dict[str, int]:
        """Get counts of cases per difficulty category."""
        counts: dict[str, int] = {}
        for case in self.cases:
            cat = case.difficulty_category or "unknown"
            counts[cat] = counts.get(cat, 0) + 1
        return counts

    def validate_all(self) -> tuple[list[str], list[str]]:
        """Validate the dataset, returning (errors, warnings).

        Errors fail validation; warnings pass but are reported.
        All problems are collected before returning.
        """
        errors: list[str] = []
        warnings: list[str] = []

        # Duplicate IDs
        seen_ids: set[str] = set()
        for i, case in enumerate(self.cases):
            if case.id in seen_ids:
                errors.append(f"case[{i}]: duplicate id '{case.id}'")
            seen_ids.add(case.id)

        # Empty questions (redundant with validator but catches any that slipped through)
        for i, case in enumerate(self.cases):
            if not case.question or not case.question.strip():
                errors.append(f"case[{i}] (id={case.id}): question must be non-empty")

        # expected_doc_ids must be strings (redundant with validator)
        for i, case in enumerate(self.cases):
            for j, doc_id in enumerate(case.expected_doc_ids):
                if not isinstance(doc_id, str):
                    errors.append(
                        f"case[{i}] (id={case.id}): expected_doc_ids[{j}] must be a string, got {type(doc_id).__name__}"
                    )

        # relevant_context must be strings (redundant with validator)
        for i, case in enumerate(self.cases):
            for j, ctx in enumerate(case.relevant_context):
                if not isinstance(ctx, str):
                    errors.append(
                        f"case[{i}] (id={case.id}): relevant_context[{j}] must be a string, got {type(ctx).__name__}"
                    )

        # Unknown difficulty categories (warning)
        for i, case in enumerate(self.cases):
            cat = case.difficulty_category
            if cat and cat not in KNOWN_DIFFICULTY_CATEGORIES:
                warnings.append(
                    f"case[{i}] (id={case.id}): unknown difficulty_category '{cat}' "
                    f"(known: {', '.join(sorted(KNOWN_DIFFICULTY_CATEGORIES))})"
                )

        return errors, warnings