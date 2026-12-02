"""
Metric base class and registry for the plugin-style metric system.

This module provides:
- Metric: Base class for all metrics (new unified interface)
- MetricRegistry: Thread-safe registry with parameterized factories, aliases,
  entry-point plugin discovery, and metadata
- register_metric: Decorator for registering metrics
- get_metric, list_metrics: Public API for metric resolution
"""

from __future__ import annotations

import inspect
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, TypeVar

from .models import EvaluationCase, MetricResult

logger = logging.getLogger(__name__)

# Type variable for metric classes
MetricT = TypeVar("MetricT", bound="Metric")


@dataclass
class MetricMetadata:
    """Metadata describing a registered metric."""

    name: str
    """Canonical metric name (e.g., 'precision_at_k', 'faithfulness')."""

    kind: str
    """Category: 'retrieval', 'generation', 'local_ml', 'agentic', 'custom'."""

    requires_ground_truth: bool = False
    """Whether the metric needs ground_truth_answer/reference."""

    requires_expected_doc_ids: bool = False
    """Whether the metric needs expected_doc_ids (retrieval metrics)."""

    requires_judge: bool = False
    """Whether the metric needs an LLM judge."""

    requires_embeddings: bool = False
    """Whether the metric needs an embedding model."""

    description: str = ""
    """Human-readable description of what the metric measures."""

    aliases: tuple[str, ...] = field(default_factory=tuple)
    """Alternative names that resolve to this metric."""

    parameters: tuple[str, ...] = field(default_factory=tuple)
    """Names of constructor parameters for parameterized metrics (e.g., ('k',))."""


class Metric:
    """
    Base class for all metrics in the new system.

    Subclasses set `name` and implement `evaluate(case) -> MetricResult`.

    The `name` can be a class attribute (fixed) or set in __init__ (parameterized).
    For parameterized metrics, also define `parameters` class attribute with
    the names of the constructor parameters.
    """

    name: str = "base_metric"
    """Metric name. Override in subclass or set in __init__ for parameterized metrics."""

    parameters: tuple[str, ...] = ()
    """Names of constructor parameters that affect the metric identity (e.g., ('k',))."""

    kind: str = "custom"
    """Category: 'retrieval', 'generation', 'local_ml', 'agentic', 'custom'."""

    requires_ground_truth: bool = False
    """Whether this metric needs ground_truth_answer/reference."""

    requires_expected_doc_ids: bool = False
    """Whether this metric needs expected_doc_ids."""

    requires_judge: bool = False
    """Whether this metric needs an LLM judge."""

    requires_embeddings: bool = False
    """Whether this metric needs an embedding model."""

    description: str = ""
    """Human-readable description of what the metric measures."""

    def evaluate(self, case: EvaluationCase) -> MetricResult:
        """
        Evaluate the metric on the given case and return a MetricResult.

        This method must be implemented by subclasses.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<Metric name={self.name!r} kind={self.kind!r}>"


# ---------------------------------------------------------------------------
# Metric Registry
# ---------------------------------------------------------------------------

class MetricRegistry:
    """
    Thread-safe registry for metrics with support for:
    - Parameterized metrics (factories with parameters)
    - Aliases
    - Entry-point plugin discovery
    - Metadata for CLI/help
    - Lazy loading of optional dependencies
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._registry: dict[str, type[Metric]] = {}
        self._factories: dict[str, Callable[..., Metric]] = {}
        self._metadata: dict[str, MetricMetadata] = {}
        self._aliases: dict[str, str] = {}  # alias -> canonical name
        self._plugins_loaded = False

    def register(
        self,
        name: str,
        factory: Callable[..., Metric] | type[Metric],
        *,
        aliases: tuple[str, ...] = (),
        overwrite: bool = False,
        kind: str = "custom",
        requires_ground_truth: bool = False,
        requires_expected_doc_ids: bool = False,
        requires_judge: bool = False,
        requires_embeddings: bool = False,
        description: str = "",
        parameters: tuple[str, ...] = (),
    ) -> None:
        """
        Register a metric class or factory.

        Args:
            name: Canonical metric name (e.g., 'precision_at_k', 'faithfulness')
            factory: Metric class or factory function that returns a Metric instance
            aliases: Alternative names that resolve to this metric
            overwrite: If False, raise on duplicate name; if True, replace silently
            kind: Category ('retrieval', 'generation', 'local_ml', 'agentic', 'custom')
            requires_ground_truth: Needs ground_truth_answer/reference
            requires_expected_doc_ids: Needs expected_doc_ids
            requires_judge: Needs an LLM judge
            requires_embeddings: Needs an embedding model
            description: Human-readable description
            parameters: Constructor parameter names for parameterized metrics
        """
        with self._lock:
            canonical = name.lower().strip()
            if canonical in self._registry and not overwrite:
                raise ValueError(
                    f"Metric '{canonical}' already registered. "
                    f"Use overwrite=True to replace."
                )

            # Determine if it's a class or factory
            if inspect.isclass(factory) and issubclass(factory, Metric):
                # It's a Metric class - create a factory that instantiates it
                def make_metric(**kwargs: Any) -> Metric:
                    return factory(**kwargs)

                # Extract metadata from class if not explicitly provided
                cls = factory
                if kind == "custom" and hasattr(cls, "kind"):
                    kind = cls.kind
                if not requires_ground_truth and hasattr(cls, "requires_ground_truth"):
                    requires_ground_truth = cls.requires_ground_truth
                if not requires_expected_doc_ids and hasattr(cls, "requires_expected_doc_ids"):
                    requires_expected_doc_ids = cls.requires_expected_doc_ids
                if not requires_judge and hasattr(cls, "requires_judge"):
                    requires_judge = cls.requires_judge
                if not requires_embeddings and hasattr(cls, "requires_embeddings"):
                    requires_embeddings = cls.requires_embeddings
                if not description and hasattr(cls, "description"):
                    description = cls.description
                if not parameters and hasattr(cls, "parameters"):
                    parameters = cls.parameters

                self._registry[canonical] = cls
                self._factories[canonical] = make_metric
            else:
                # It's a factory function
                self._factories[canonical] = factory

            # Store metadata
            self._metadata[canonical] = MetricMetadata(
                name=canonical,
                kind=kind,
                requires_ground_truth=requires_ground_truth,
                requires_expected_doc_ids=requires_expected_doc_ids,
                requires_judge=requires_judge,
                requires_embeddings=requires_embeddings,
                description=description,
                aliases=aliases,
                parameters=parameters,
            )

            # Register aliases
            for alias in aliases:
                alias_lower = alias.lower().strip()
                if alias_lower in self._aliases and not overwrite:
                    raise ValueError(
                        f"Alias '{alias_lower}' already points to '{self._aliases[alias_lower]}'. "
                        f"Use overwrite=True to replace."
                    )
                self._aliases[alias_lower] = canonical

            logger.debug("Registered metric: %s (aliases: %s)", canonical, aliases)

    def register_class(
        self,
        cls: type[Metric],
        *,
        aliases: tuple[str, ...] = (),
        overwrite: bool = False,
    ) -> type[Metric]:
        """
        Decorator-style registration for a Metric class.

        Usage:
            @registry.register_class
            class MyMetric(Metric):
                name = "my_metric"
                ...
        """
        # Determine canonical name from class
        try:
            if hasattr(cls, "name") and isinstance(cls.name, str) and cls.name != "base_metric":
                name = cls.name
            else:
                # Try to instantiate to get name
                instance = cls()
                name = instance.name
        except (TypeError, AttributeError) as e:
            raise AttributeError(f"Cannot determine name for metric class {cls}: {e}")

        self.register(
            name,
            cls,
            aliases=aliases,
            overwrite=overwrite,
        )
        return cls

    def register_metadata_only(
        self,
        name: str,
        *,
        kind: str = "custom",
        requires_ground_truth: bool = False,
        requires_expected_doc_ids: bool = False,
        requires_judge: bool = False,
        requires_embeddings: bool = False,
        description: str = "",
        aliases: tuple[str, ...] = (),
        parameters: tuple[str, ...] = (),
        overwrite: bool = False,
    ) -> None:
        """
        Register metric metadata without a factory (for informational/listing purposes).

        Use this for metrics that don't conform to the new Metric interface
        (e.g., trajectory metrics with different input types) but should still
        appear in `list_metrics()` and `metrics list` CLI output.

        Args:
            name: Canonical metric name
            kind: Category ('retrieval', 'generation', 'local_ml', 'agentic', 'custom')
            requires_ground_truth: Needs ground_truth_answer/reference
            requires_expected_doc_ids: Needs expected_doc_ids
            requires_judge: Needs an LLM judge
            requires_embeddings: Needs an embedding model
            description: Human-readable description
            aliases: Alternative names
            parameters: Constructor parameter names
            overwrite: If False, raise on duplicate name
        """
        with self._lock:
            canonical = name.lower().strip()
            if canonical in self._metadata and not overwrite:
                raise ValueError(
                    f"Metric '{canonical}' already registered. "
                    f"Use overwrite=True to replace."
                )

            self._metadata[canonical] = MetricMetadata(
                name=canonical,
                kind=kind,
                requires_ground_truth=requires_ground_truth,
                requires_expected_doc_ids=requires_expected_doc_ids,
                requires_judge=requires_judge,
                requires_embeddings=requires_embeddings,
                description=description,
                aliases=aliases,
                parameters=parameters,
            )

            for alias in aliases:
                alias_lower = alias.lower().strip()
                if alias_lower in self._aliases and not overwrite:
                    raise ValueError(
                        f"Alias '{alias_lower}' already points to '{self._aliases[alias_lower]}'. "
                        f"Use overwrite=True to replace."
                    )
                self._aliases[alias_lower] = canonical

            logger.debug("Registered metadata-only metric: %s", canonical)

    def get(self, name: str, **params: Any) -> Metric:
        """
        Get a metric instance by name, with optional parameters.

        Args:
            name: Metric name or alias (e.g., 'precision_at_5', 'faithfulness')
                  Can also be parameterized like 'precision_at_5' which extracts k=5.
            **params: Constructor parameters for parameterized metrics (e.g., k=5)

        Returns:
            Metric instance ready to use

        Raises:
            KeyError: If metric not found (with suggestion for similar names)
            TypeError: If invalid parameters provided
        """
        with self._lock:
            canonical = self._resolve_name(name)

            # Load plugins on first access if not already loaded
            if not self._plugins_loaded:
                self._load_plugins()

            factory = self._factories.get(canonical)
            if factory is None:
                available = self.list_names()
                raise KeyError(
                    f"Unknown metric '{name}'. Available: {', '.join(sorted(available))}"
                )

            # Extract parameter from name if parameterized (e.g., precision_at_5 -> k=5)
            extracted_params = self._extract_param(name)
            if extracted_params:
                # Merge extracted params with explicit params (explicit wins)
                merged_params = {**extracted_params, **params}
            else:
                merged_params = params

            try:
                return factory(**merged_params)
            except TypeError as e:
                # Provide more helpful error message
                meta = self._metadata.get(canonical)
                param_names = meta.parameters if meta else ()
                raise TypeError(
                    f"Invalid parameters for metric '{name}'. "
                    f"Expected: {param_names}. Error: {e}"
                ) from e

    def get_factory(self, name: str) -> Callable[..., Metric]:
        """Get the factory function for a metric (for advanced use cases)."""
        with self._lock:
            canonical = self._resolve_name(name)
            factory = self._factories.get(canonical)
            if factory is None:
                available = self.list_names()
                raise KeyError(
                    f"Unknown metric '{name}'. Available: {', '.join(sorted(available))}"
                )
            return factory

    def get_metadata(self, name: str) -> MetricMetadata:
        """Get metadata for a metric by name or alias."""
        with self._lock:
            canonical = self._resolve_name(name)
            meta = self._metadata.get(canonical)
            if meta is None:
                available = self.list_names()
                raise KeyError(
                    f"Unknown metric '{name}'. Available: {', '.join(sorted(available))}"
                )
            return meta

    def list_names(self) -> list[str]:
        """List all registered canonical metric names (unique)."""
        with self._lock:
            names = set(self._registry.keys()) | set(self._factories.keys())
            return sorted(names)

    def list_all(self) -> list[MetricMetadata]:
        """List all registered metrics with full metadata."""
        with self._lock:
            return list(self._metadata.values())

    def list_by_kind(self, kind: str) -> list[MetricMetadata]:
        """List metrics filtered by kind/category."""
        with self._lock:
            return [m for m in self._metadata.values() if m.kind == kind]

    def register_parametric_prefix(self, prefix: str, base_name: str) -> None:
        """
        Register a parameterized metric prefix.

        Args:
            prefix: The prefix to match (e.g., 'precision_at_')
            base_name: The canonical metric name to delegate to (e.g., 'precision_at_k')
        """
        with self._lock:
            prefix_lower = prefix.lower().strip()
            if prefix_lower in _parametric_prefixes:
                raise ValueError(f"Parametric prefix '{prefix_lower}' already registered")
            _parametric_prefixes[prefix_lower] = base_name.lower().strip()

    def _resolve_name(self, name: str) -> str:
        """Resolve a name or alias to canonical name."""
        name_lower = name.lower().strip()
        # Check direct match first
        if name_lower in self._registry or name_lower in self._factories:
            return name_lower
        # Check aliases
        if name_lower in self._aliases:
            return self._aliases[name_lower]
        # Check parameterized prefixes (e.g., "precision_at_5" -> "precision_at_k")
        for prefix, base_name in _parametric_prefixes.items():
            if name_lower.startswith(prefix):
                suffix = name_lower[len(prefix):]
                if suffix.isdigit():
                    return base_name
        # Not found - will raise in caller with suggestions
        return name_lower

    def _extract_param(self, name: str) -> dict[str, Any] | None:
        """Extract parameter from parameterized metric name (e.g., 'precision_at_5' -> {'k': 5})."""
        name_lower = name.lower().strip()
        for prefix, base_name in _parametric_prefixes.items():
            if name_lower.startswith(prefix):
                suffix = name_lower[len(prefix):]
                if suffix.isdigit():
                    # Determine parameter name from base metric's metadata
                    meta = self._metadata.get(base_name)
                    if meta and meta.parameters:
                        return {meta.parameters[0]: int(suffix)}
        return None

    def _load_plugins(self) -> None:
        """Load metrics from entry points (group: 'rag_score.metrics')."""
        if self._plugins_loaded:
            return

        self._plugins_loaded = True
        try:
            eps = entry_points(group="rag_score.metrics")
            for ep in eps:
                try:
                    factory = ep.load()
                    # Entry point name becomes the metric name
                    self.register(
                        ep.name,
                        factory,
                        overwrite=False,  # Don't overwrite built-ins
                    )
                    logger.info("Loaded metric plugin: %s", ep.name)
                except (ImportError, AttributeError, TypeError, ValueError) as e:
                    # Plugin loading must never crash import/CLI
                    logger.warning(
                        "Failed to load metric plugin '%s': %s",
                        ep.name,
                        e,
                    )
        except (ImportError, AttributeError) as e:
            logger.debug("No metric plugins found or error loading: %s", e)


# Global registry instance
_registry = MetricRegistry()

# Parameterized metric prefixes (name_prefix -> base_name)
# These allow resolving "precision_at_5" -> factory for "precision_at_k" with k=5
_parametric_prefixes: dict[str, str] = {}


# ---------------------------------------------------------------------------
# Public API (backward compatible)
# ---------------------------------------------------------------------------

def register_metric(
    cls: type[MetricT],
    *,
    aliases: tuple[str, ...] = (),
    overwrite: bool = False,
) -> type[MetricT]:
    """
    Decorator to register a metric class.

    Accepts both new Metric subclasses and legacy metric subclasses.

    Usage:
        @register_metric
        class MyMetric(Metric):
            name = "my_metric"
            ...

    For legacy metrics (old rag_score.metrics.base.Metric), a LegacyMetricAdapter
    is automatically created to conform to the new Metric interface.
    """
    # Check if it's already a new Metric subclass
    if issubclass(cls, Metric):
        _registry.register_class(cls, aliases=aliases, overwrite=overwrite)
        return cls

    # Legacy metric - wrap in adapter
    from rag_score.metrics.base import Metric as LegacyMetric

    if not issubclass(cls, LegacyMetric):
        raise TypeError(
            f"Only Metric subclasses (new or legacy) can be registered, got {cls}"
        )

    # Get the metric name from the class attribute (legacy metrics set this)
    legacy_name = getattr(cls, "name", None)
    if not legacy_name or not isinstance(legacy_name, str):
        raise AttributeError(f"Legacy metric {cls} must have a 'name' class attribute")

    # Create adapter class
    # Copy metadata attributes from legacy metric class
    adapter_kind = getattr(cls, "kind", "custom")
    adapter_description = getattr(cls, "description", "")
    adapter_requires_ground_truth = getattr(cls, "requires_ground_truth", False)
    adapter_requires_expected_doc_ids = getattr(cls, "requires_expected_doc_ids", False)
    adapter_requires_embeddings = getattr(cls, "requires_embeddings", False)
    adapter_parameters = getattr(cls, "parameters", ())

    class LegacyMetricAdapter(Metric):
        """Adapter that wraps a legacy metric to conform to the new Metric interface."""

        name = legacy_name
        kind = adapter_kind
        requires_judge = getattr(cls, "requires_api_key", False)
        requires_ground_truth = adapter_requires_ground_truth
        requires_expected_doc_ids = adapter_requires_expected_doc_ids
        requires_embeddings = adapter_requires_embeddings
        description = adapter_description
        parameters = adapter_parameters

        def __init__(self, **kwargs: Any) -> None:
            # Instantiate the legacy metric with provided kwargs
            self._legacy_metric = cls(**kwargs)
            # Use the instance's name (set in legacy metric's __init__)
            self.name = getattr(self._legacy_metric, "name", legacy_name)

        def evaluate(self, case: EvaluationCase) -> MetricResult:
            """
            Convert EvaluationCase to TestCase and EvalResult, then call the legacy metric.
            """
            from rag_score.core.types import EvalResult, RetrievedChunk

            # Convert EvaluationCase to TestCase
            test_case = case.to_test_case()

            # Build EvalResult from EvaluationCase
            retrieved_chunks: list[RetrievedChunk] = []
            if case.metadata.get("retrieved_doc_ids") is not None:
                doc_ids = case.metadata["retrieved_doc_ids"]
                texts = case.contexts
                scores = case.metadata.get("retrieved_scores", [None] * len(texts))

                for doc_id, text, score in zip(doc_ids, texts, scores):
                    retrieved_chunks.append(RetrievedChunk(doc_id=doc_id, text=text, score=score))
            else:
                for text in case.contexts:
                    retrieved_chunks.append(RetrievedChunk(doc_id=None, text=text, score=None))

            eval_result = EvalResult(
                evaluation_id="",
                run_id="",
                test_case_id=case.id,
                retrieved_context=retrieved_chunks,
                generated_answer=case.answer,
                retrieval_latency_ms=case.metadata.get("retrieval_latency_ms"),
                generation_latency_ms=case.metadata.get("generation_latency_ms"),
                total_tokens=case.metadata.get("total_tokens"),
                estimated_cost_usd=case.metadata.get("estimated_cost_usd"),
                error=case.metadata.get("error"),
            )

            # Call the legacy metric's score method (which is async)
            import asyncio

            try:
                # Check if we're already in an event loop
                try:
                    asyncio.get_running_loop()
                    # We're in a running loop - create a task and run it
                    # This requires the caller to be async, so we need a different approach
                    # For sync evaluate(), we need to run the coroutine in the loop
                    # But since evaluate() is sync, we can't await. Use run_coroutine_threadsafe
                    # or run in a new thread with a new event loop.
                    # Simplest: if there's a running loop, we can't use asyncio.run.
                    # Instead, we'll use the legacy metric's sync fallback or run in a new loop.
                    import concurrent.futures

                    def run_in_new_loop():
                        new_loop = asyncio.new_event_loop()
                        try:
                            return new_loop.run_until_complete(
                                self._legacy_metric.score(test_case, eval_result)
                            )
                        finally:
                            new_loop.close()

                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                        future = executor.submit(run_in_new_loop)
                        score = future.result()
                except RuntimeError:
                    # No running loop - safe to use asyncio.run
                    score = asyncio.run(self._legacy_metric.score(test_case, eval_result))  # type: ignore[no-any-return]
            except AttributeError:
                # If the legacy metric doesn't have an async score method, try the sync one
                score = self._legacy_metric.score(test_case, eval_result)  # type: ignore[no-any-return]

            return MetricResult(
                score_id="",
                evaluation_id="",
                metric_name=self.name,
                score_value=score,
                judge_reasoning=None,
            )

        # Delegate score_with_reasoning to the legacy metric if available
        async def score_with_reasoning(self, test_case: Any, result: Any) -> tuple[float, str | None]:
            """Delegate to legacy metric's score_with_reasoning."""
            if hasattr(self._legacy_metric, "score_with_reasoning"):
                return await self._legacy_metric.score_with_reasoning(test_case, result)
            # Fallback: call score and return None for reasoning
            score = await self._legacy_metric.score(test_case, result)
            return score, None

    # Register the adapter
    _registry.register_class(LegacyMetricAdapter, aliases=aliases, overwrite=overwrite)
    return cls


def get_metric(name: str, **params: Any) -> Metric:
    """
    Get a metric instance by name from the registry.

    Args:
        name: Metric name or alias (e.g., 'precision_at_5', 'faithfulness')
        **params: Constructor parameters for parameterized metrics (e.g., k=5)

    Returns:
        Metric instance ready to use
    """
    return _registry.get(name, **params)


def get_metric_factory(name: str) -> Callable[..., Metric]:
    """Get the factory function for a metric."""
    return _registry.get_factory(name)


def get_metric_metadata(name: str) -> MetricMetadata:
    """Get metadata for a metric by name or alias."""
    return _registry.get_metadata(name)


def list_metrics() -> list[str]:
    """List all registered metric names."""
    return _registry.list_names()


def list_metrics_with_metadata() -> list[MetricMetadata]:
    """List all registered metrics with full metadata."""
    return _registry.list_all()


def list_metrics_by_kind(kind: str) -> list[MetricMetadata]:
    """List metrics filtered by kind/category."""
    return _registry.list_by_kind(kind)


def register_metric_metadata_only(
    name: str,
    *,
    kind: str = "custom",
    requires_ground_truth: bool = False,
    requires_expected_doc_ids: bool = False,
    requires_judge: bool = False,
    requires_embeddings: bool = False,
    description: str = "",
    aliases: tuple[str, ...] = (),
    parameters: tuple[str, ...] = (),
    overwrite: bool = False,
) -> None:
    """
    Register metric metadata without a factory (for informational/listing purposes).

    Use this for metrics that don't conform to the new Metric interface
    (e.g., trajectory metrics with different input types) but should still
    appear in `list_metrics()` and `metrics list` CLI output.
    """
    _registry.register_metadata_only(
        name,
        kind=kind,
        requires_ground_truth=requires_ground_truth,
        requires_expected_doc_ids=requires_expected_doc_ids,
        requires_judge=requires_judge,
        requires_embeddings=requires_embeddings,
        description=description,
        aliases=aliases,
        parameters=parameters,
        overwrite=overwrite,
    )