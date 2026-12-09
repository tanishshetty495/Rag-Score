"""Experiment run tracking models (Pydantic v2).

These models define the structure of a RunRecord, which captures
a complete snapshot of an evaluation run for later analysis and comparison.

Experimental: API may change without notice.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _generate_run_id() -> str:
    """Generate a filesystem-safe run ID: UTC timestamp + short random suffix."""
    # Format: YYYYMMDD-HHMMSS-xxxx (xxxx = 4 hex chars from uuid)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:4]
    return f"{timestamp}-{suffix}"


class DatasetInfo(BaseModel):
    """Information about the dataset used in the run."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    case_count: int
    content_hash: str
    path: str  # Relative path or filename only
    inferred: bool = False  # True if name/version inferred from filename


class MetricInfo(BaseModel):
    """Information about a metric used in the run."""

    model_config = ConfigDict(extra="forbid")

    name: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class JudgeInfo(BaseModel):
    """Information about the judge/model used (provider + model name only)."""

    model_config = ConfigDict(extra="forbid")

    provider: str  # e.g., "openai", "anthropic", "local"
    model: str
    # base_url is intentionally omitted for privacy; if present in config, credentials are redacted


class EnvironmentInfo(BaseModel):
    """Environment information for reproducibility."""

    model_config = ConfigDict(extra="forbid")

    rag_score_version: str
    python_version: str
    platform: str
    git_commit: str | None = None


class AggregateInfo(BaseModel):
    """Aggregate statistics for a single metric."""

    model_config = ConfigDict(extra="forbid")

    mean: float | None = None
    scored_count: int = 0
    error_count: int = 0


class PerformanceInfo(BaseModel):
    """Performance metrics for the run."""

    model_config = ConfigDict(extra="forbid")

    # Latency in milliseconds (retrieval + generation)
    latency_mean_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None

    # Token usage (from telemetry)
    total_tokens: int | None = None
    total_tokens_estimated: bool = False

    # Cost in USD (from telemetry)
    total_cost_usd: float | None = None
    total_cost_estimated: bool = False

    # Retries (from judge cache if available)
    total_retries: int = 0


class RunRecord(BaseModel):
    """Complete record of an evaluation run.

    This is the primary artifact stored by the experiment tracking system.
    It captures everything needed to reproduce, analyze, and compare runs.
    """

    model_config = ConfigDict(
        extra="forbid",
        ser_json_bytes="utf8",
    )

    schema_version: int = Field(default=1, description="Record schema version")
    run_id: str = Field(description="Unique, sortable run identifier")
    project_name: str = Field(description="Project name for grouping runs")
    created_at: datetime = Field(default_factory=_utcnow, description="Run start time (UTC)")
    status: Literal["completed", "failed"] = Field(description="Run completion status")
    duration_seconds: float | None = Field(default=None, description="Total run duration")

    environment: EnvironmentInfo = Field(description="Environment snapshot")
    dataset: DatasetInfo = Field(description="Dataset information")
    config_snapshot: dict[str, Any] = Field(description="Full run config (secrets redacted)")
    metrics: list[MetricInfo] = Field(default_factory=list, description="Metrics used")
    judge_info: JudgeInfo | None = Field(default=None, description="Judge/model info")
    seed: int | None = Field(default=None, description="Random seed if set")

    aggregates: dict[str, AggregateInfo] = Field(
        default_factory=dict, description="Per-metric aggregates"
    )
    performance: PerformanceInfo = Field(
        default_factory=PerformanceInfo, description="Performance summary"
    )

    notes: str | None = Field(default=None, description="User-provided notes")
    tags: list[str] = Field(default_factory=list, description="User-provided tags")

    @field_validator("run_id")
    @classmethod
    def validate_run_id(cls, v: str) -> str:
        """Validate run ID is filesystem-safe."""
        if not v or not v.strip():
            raise ValueError("run_id must be non-empty")

        # Check for path separators
        if "/" in v or "\\" in v:
            raise ValueError("run_id must not contain path separators")

        # Check for directory traversal
        if ".." in v:
            raise ValueError("run_id must not contain '..'")

        # Check for Windows reserved names
        reserved = {
            "con", "prn", "aux", "nul",
            "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9",
            "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
        }
        if v.lower() in reserved:
            raise ValueError(f"run_id '{v}' is a reserved name")

        # Check for colons (Windows)
        if ":" in v:
            raise ValueError("run_id must not contain ':'")

        # Length cap
        if len(v) > 100:
            raise ValueError("run_id must not exceed 100 characters")

        # Safe characters only
        if not re.match(r"^[A-Za-z0-9._-]+$", v):
            raise ValueError("run_id may only contain alphanumerics, underscore, hyphen, and dot")

        return v

    @field_validator("project_name")
    @classmethod
    def validate_project_name(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("project_name must be non-empty")
        # Similar validation as run_id but slightly more permissive
        if not re.match(r"^[A-Za-z0-9._-]+$", v):
            raise ValueError("project_name may only contain alphanumerics, underscore, hyphen, and dot")
        return v


# Import re at module level for validators
import re