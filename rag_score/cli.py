"""CLI entrypoint: `rageval run config.yaml`

Deliberately keeps config loading dependency-light: JSON configs work
with zero extra installs; YAML configs need the `yaml` extra
(pip install rag-score[yaml]) since PyYAML isn't in core deps.

Config format:
    dataset: test_set.json
    retriever: my_module:my_retriever      # "module.path:attribute"
    generator: my_module:my_generator
    metrics: [precision_at_5, recall_at_5, mrr, ndcg_at_5]
    top_k: 5
    max_concurrency: 8
    output: results.json                   # optional, raw per-row dump
"""

from __future__ import annotations

import asyncio
import importlib
import json
import statistics
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click

# Import our stats module for significance testing
from rag_score import __version__, stats

try:
    import yaml
except ImportError:
    yaml = None

from rag_score.adapters.base import (
    CallableGeneratorAdapter,
    CallableRetrieverAdapter,
    GeneratorAdapter,
    RetrieverAdapter,
)
from rag_score.agentic.adapters import AgentAdapter, CallableAgentAdapter
from rag_score.agentic.metrics.tool_call_order import ToolCallOrderCorrectness
from rag_score.agentic.metrics.tool_selection_precision import ToolSelectionPrecision
from rag_score.agentic.metrics.tool_selection_recall import ToolSelectionRecall
from rag_score.agentic.metrics_base import TrajectoryMetric
from rag_score.agentic.runner import TrajectoryRunConfig, run_trajectory_evaluation
from rag_score.agentic.types import load_trajectory_dataset
from rag_score.cache import JudgeCache
from rag_score.core.dataset import load_dataset
from rag_score.core.metric import get_metric, get_metric_metadata, list_metrics_with_metadata
from rag_score.core.runner import RunConfig, RunReport, run_evaluation
from rag_score.core.types import DimRun, MetricScore
from rag_score.datasets import benchmark_group
from rag_score.experiments import (
    ExperimentStore,
    RunDirectoryExistsError,
    build_run_record,
    compare_runs,
    format_comparison_table,
    validate_run_id,
)
from rag_score.export.sqlite_export import export_to_sqlite
from rag_score.judges.base import LLMJudge
from rag_score.metrics.base import Metric
from rag_score.report.html_report import generate_html_report
from rag_score.synthesize import load_documents_from_dir, synthesize_test_set
from rag_score.telemetry import TelemetryConfig

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def _load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise click.ClickException(f"Config file not found: {path}")

    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:
            raise click.ClickException(
                "PyYAML is required for .yaml configs. "
                "Install it with: pip install rag-score[yaml]  "
                "(or use a .json config instead)"
            ) from e
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Dynamic "module:attribute" resolution for retriever/generator refs
# ---------------------------------------------------------------------------


def _import_from_string(ref: str):
    """Resolve 'my_module.submodule:my_function' to the actual object,
    importing the user's own code from their working directory.
    """
    if ":" not in ref:
        raise click.ClickException(
            f"Invalid reference '{ref}' - expected format 'module.path:attribute'"
        )
    module_path, _, attr_name = ref.partition(":")

    # So `rageval run config.yaml` finds user modules in the cwd, not
    # just installed packages.
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))

    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        raise click.ClickException(f"Could not import module '{module_path}': {e}") from e

    if not hasattr(module, attr_name):
        raise click.ClickException(f"Module '{module_path}' has no attribute '{attr_name}'")
    return getattr(module, attr_name)


def _resolve_retriever(ref: str) -> RetrieverAdapter:
    obj = _import_from_string(ref)
    if isinstance(obj, RetrieverAdapter):
        return obj
    return CallableRetrieverAdapter(obj)  # plain function -> wrap it


def _resolve_generator(ref: str) -> GeneratorAdapter:
    obj = _import_from_string(ref)
    if isinstance(obj, GeneratorAdapter):
        return obj
    return CallableGeneratorAdapter(obj)


def _resolve_agent(ref: str) -> AgentAdapter:
    obj = _import_from_string(ref)
    if isinstance(obj, AgentAdapter):
        return obj
    return CallableAgentAdapter(obj)


# ---------------------------------------------------------------------------
# Judge construction from config: {"provider": "openai"|"anthropic"|"local", "model": ...}
# ---------------------------------------------------------------------------


def _build_judge(judge_config: dict[str, Any] | None) -> LLMJudge | None:
    if not judge_config:
        return None

    provider = judge_config.get("provider", "").strip().lower()
    model = judge_config.get("model")
    api_key = judge_config.get("api_key")  # falls back to provider's env var if omitted

    # Shared by every provider - only pass through what's actually set,
    # so each judge class's own defaults (2 retries, 1s base delay)
    # still apply when the config leaves these unspecified.
    retry_kwargs: dict[str, Any] = {}
    if "max_retries" in judge_config:
        retry_kwargs["max_retries"] = judge_config["max_retries"]
    if "retry_base_delay" in judge_config:
        retry_kwargs["retry_base_delay"] = judge_config["retry_base_delay"]

    # Cache configuration
    cache_config_dict = judge_config.get("cache")
    cache: JudgeCache | None = None
    if cache_config_dict and cache_config_dict.get("enabled", False):
        from rag_score.cache import CacheConfig, get_cache_backend

        cache_config = CacheConfig(
            backend=cache_config_dict.get("backend", "memory"),
            path=cache_config_dict.get("path", ".ragmark_cache/judge_cache.db"),
            max_age_seconds=cache_config_dict.get("max_age_seconds"),
            ignore_cache=cache_config_dict.get("ignore_cache", False),
        )
        print(f"Cache config: {cache_config}")
        cache = get_cache_backend(cache_config)
        print(f"Cache backend: {cache} (type: {type(cache)})")

    if provider == "openai":
        from rag_score.judges.openai_judge import OpenAIJudge

        kwargs = {"api_key": api_key, **retry_kwargs}
        if model:
            kwargs["model"] = model
        kwargs["cache"] = cache
        return OpenAIJudge(**kwargs)

    if provider == "anthropic":
        from rag_score.judges.anthropic_judge import AnthropicJudge

        kwargs = {"api_key": api_key, **retry_kwargs}
        if model:
            kwargs["model"] = model
        kwargs["cache"] = cache
        return AnthropicJudge(**kwargs)

    if provider == "local":
        from rag_score.judges.local_judge import LocalJudge

        if not model:
            raise click.ClickException(
                "The 'local' judge provider requires a 'model' field, e.g. "
                '"model": "llama3.1" (the model name as your local server knows it).'
            )
        kwargs = {"model": model, **retry_kwargs}
        base_url = judge_config.get("base_url")
        if base_url:
            kwargs["base_url"] = base_url
        kwargs["cache"] = cache
        return LocalJudge(**kwargs)

    raise click.ClickException(
        f"Unknown judge provider '{provider}'. Available: openai, anthropic, local"
    )


# ---------------------------------------------------------------------------
# Metric name -> instance resolution via registry
# ---------------------------------------------------------------------------


def _build_metric(name: str, judge: LLMJudge | None, encoder_model: str | None = None) -> Metric:
    """Build a metric instance using the registry.

    For judge-based metrics, the judge is passed as a parameter.
    For local ML metrics, the encoder_model is passed as a parameter.
    Parameterized metrics (precision_at_5, etc.) are handled by the registry.
    """
    name = name.strip().lower()

    # Get metadata to check requirements
    try:
        meta = get_metric_metadata(name)
    except KeyError as e:
        available = list_metrics_with_metadata()
        available_names = [m.name for m in available]
        raise click.ClickException(
            f"Unknown metric '{name}'. Available: {', '.join(sorted(available_names))}"
        ) from e

    # Check if judge is required but not provided
    if meta.requires_judge and judge is None:
        raise click.ClickException(
            f"Metric '{name}' requires an LLM judge, but no 'judge' section was "
            f"found in the config. Add e.g.:\n"
            f'  judge: {{"provider": "openai", "model": "gpt-4o-mini"}}'
        )

    # Build parameters
    params: dict[str, Any] = {}
    if meta.requires_judge:
        params["judge"] = judge
    if meta.requires_embeddings and encoder_model:
        params["model_name"] = encoder_model

    # Get metric from registry (handles parameterized names like precision_at_5)
    try:
        return get_metric(name, **params)
    except TypeError as e:
        raise click.ClickException(f"Invalid parameters for metric '{name}': {e}") from e
    except KeyError as e:
        available = list_metrics_with_metadata()
        available_names = [m.name for m in available]
        raise click.ClickException(
            f"Unknown metric '{name}'. Available: {', '.join(sorted(available_names))}"
        ) from e


# ---------------------------------------------------------------------------
# Summary table (terminal + $GITHUB_STEP_SUMMARY-friendly markdown)
# ---------------------------------------------------------------------------


def _summarize(scores: list[MetricScore], num_results: int, num_errors: int) -> dict[str, float]:
    by_metric: dict[str, list[float]] = {}
    for s in scores:
        by_metric.setdefault(s.metric_name, []).append(s.score_value)
    return {name: statistics.mean(values) for name, values in by_metric.items()}


def _print_summary(summary: dict[str, float], num_results: int, num_errors: int) -> None:
    click.echo(f"\nEvaluated {num_results} test cases ({num_errors} failed)\n")
    if not summary:
        click.echo("No scores computed.")
        return
    name_width = max(len(n) for n in summary) + 2
    click.echo(f"{'Metric'.ljust(name_width)}Score")
    click.echo("-" * (name_width + 8))
    for name, value in summary.items():
        click.echo(f"{name.ljust(name_width)}{value:.3f}")


def _write_github_step_summary(
    summary: dict[str, float], num_results: int, num_errors: int
) -> None:
    """Append a markdown table to $GITHUB_STEP_SUMMARY if running in GitHub Actions,
    so results show up directly in the workflow run UI with no extra config.
    """
    import os

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return

    lines = [
        "## rag-score results",
        f"Evaluated {num_results} test cases ({num_errors} failed)",
        "",
        "| Metric | Score |",
        "|---|---|",
    ]
    for name, value in summary.items():
        lines.append(f"| {name} | {value:.3f} |")

    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


@click.group()
@click.version_option(version=__version__)
def cli() -> None:
    """rag-score: framework-agnostic RAG evaluation, zero lock-in."""


@cli.command()
@click.argument("config_path", type=click.Path(exists=True))
def run(config_path: str) -> None:
    """Run an evaluation from a YAML or JSON config file."""
    config = _load_config(config_path)

    required = ["dataset", "retriever", "generator", "metrics"]
    missing = [k for k in required if k not in config]
    if missing:
        raise click.ClickException(f"Config is missing required field(s): {', '.join(missing)}")

    # Load dataset (may be BenchmarkDataset or legacy list)
    dataset = load_dataset(config["dataset"])
    test_cases = dataset.cases if hasattr(dataset, "cases") else dataset
    dataset_path = config["dataset"]

    retriever = _resolve_retriever(config["retriever"])
    generator = _resolve_generator(config["generator"])
    judge = _build_judge(config.get("judge"))
    encoder_model = config.get("encoder_model")
    metrics = [_build_metric(name, judge, encoder_model) for name in config["metrics"]]

    telemetry_config = None
    if "telemetry" in config:
        telemetry_settings = config["telemetry"]
        kwargs: dict[str, Any] = {}
        if "model" in telemetry_settings:
            kwargs["model_name"] = telemetry_settings["model"]
        if "pricing" in telemetry_settings:
            # JSON can't express tuples, so a config's pricing table
            # comes in as {"model": [prompt_price, completion_price]} -
            # convert to the tuple shape TelemetryConfig expects.
            kwargs["pricing"] = {
                model: tuple(prices) for model, prices in telemetry_settings["pricing"].items()
            }
        telemetry_config = TelemetryConfig(**kwargs)

    # Handle experiment tracking config
    experiment_config = config.get("experiment", {})
    track_experiment = experiment_config.get("track", False)
    experiment_project = experiment_config.get("project_name", config.get("project_name", "default"))
    experiment_notes = experiment_config.get("notes")
    experiment_tags = experiment_config.get("tags", [])
    experiment_dir = experiment_config.get("dir")

    # Validate experiment config if present
    if "experiment" in config and not isinstance(experiment_config, dict):
        raise click.ClickException("'experiment' config section must be a dictionary")

    run_config = RunConfig(
        run_id=f"run-{Path(config_path).stem}",
        project_name=experiment_project,
        top_k=config.get("top_k", 5),
        max_concurrency=config.get("max_concurrency", 8),
        telemetry=telemetry_config,
    )

    # Prepare for experiment tracking
    start_time = datetime.now(timezone.utc)
    experiment_store: ExperimentStore | None = None
    if track_experiment:
        experiment_store = ExperimentStore(base_path=experiment_dir)

    click.echo(f"Running {len(test_cases)} test cases with {len(metrics)} metrics...")
    report: RunReport | None = None
    error_message: str | None = None
    status = "completed"
    try:
        with click.progressbar(length=len(test_cases), label="Evaluating") as bar:
            report = asyncio.run(
                run_evaluation(
                    test_cases,
                    retriever,
                    generator,
                    metrics,
                    run_config,
                    on_progress=lambda: bar.update(1),
                )
            )
    except KeyboardInterrupt:
        error_message = "interrupted"
        status = "failed"
        click.echo("\nRun interrupted.")
        # Write experiment record if tracking enabled
        if track_experiment and experiment_store is not None:
            end_time = datetime.now(timezone.utc)
            record = build_run_record(
                report=RunReport(run_id=run_config.run_id, results=[], scores=[]),
                run_config=run_config,
                test_cases=test_cases,
                dataset=dataset,
                dataset_path=dataset_path,
                metrics=metrics,
                judge=judge,
                raw_config=config,
                start_time=start_time,
                end_time=end_time,
                status="failed",
                error_message=error_message,
                notes=experiment_notes,
                tags=experiment_tags,
            )
            try:
                experiment_store.save(record)
            except (RunDirectoryExistsError, OSError) as e:
                warnings.warn(f"Failed to write experiment record for failed run: {e}", RuntimeWarning)
        raise click.ClickException(f"Evaluation failed: {error_message}") from None
    except Exception as e:  # noqa: BLE001 - intentionally broad, see comment below
        # A metric raising (e.g. a local ML model failing to download,
        # no network for an API judge) isn't isolated per-test-case the
        # way retrieval/generation failures are - it aborts the whole
        # run. Surface it as a clean error here rather than a raw
        # traceback through library internals.
        error_message = f"{type(e).__name__}: {e}"
        status = "failed"
        if track_experiment and experiment_store is not None:
            # Still write a failed record before raising
            end_time = datetime.now(timezone.utc)
            record = build_run_record(
                report=RunReport(run_id=run_config.run_id, results=[], scores=[]),
                run_config=run_config,
                test_cases=test_cases,
                dataset=dataset,
                dataset_path=dataset_path,
                metrics=metrics,
                judge=judge,
                raw_config=config,
                start_time=start_time,
                end_time=end_time,
                status="failed",
                error_message=error_message,
                notes=experiment_notes,
                tags=experiment_tags,
            )
            try:
                experiment_store.save(record)
            except (RunDirectoryExistsError, OSError) as e:
                # Never fail the run because of experiment tracking issues
                warnings.warn(f"Failed to write experiment record for failed run: {e}", RuntimeWarning)
        raise click.ClickException(
            f"Evaluation failed: {error_message}\n\n"
            f"If this is a local ML metric (local_faithfulness, "
            f"local_answer_relevance), the model may need to download on "
            f"first use - check your internet connection, or pre-download "
            f'it with: python -c "from sentence_transformers import '
            f"SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')\""
        ) from None

    end_time = datetime.now(timezone.utc)

    num_errors = sum(1 for r in report.results if r.error is not None) if report else 0
    summary = _summarize(report.scores, len(report.results), num_errors) if report else {}

    _print_summary(summary, len(report.results) if report else 0, num_errors)
    _write_github_step_summary(summary, len(report.results) if report else 0, num_errors)

    # Print cache effectiveness if caching was enabled
    if judge is not None and hasattr(judge, "cache") and judge.cache is not None:
        hits, misses = judge.cache.stats()
        total = hits + misses
        if total > 0:
            hit_rate = (hits / total) * 100
            click.echo(f"Judge cache: {hits} hits, {misses} misses ({hit_rate:.0f}% hit rate)")
        else:
            click.echo("Judge cache: 0 hits, 0 misses (0% hit rate)")

    # Write experiment record if tracking enabled
    if track_experiment and experiment_store is not None and report is not None:
        record = build_run_record(
            report=report,
            run_config=run_config,
            test_cases=test_cases,
            dataset=dataset,
            dataset_path=dataset_path,
            metrics=metrics,
            judge=judge,
            raw_config=config,
            start_time=start_time,
            end_time=end_time,
            status=status,
            error_message=error_message,
            notes=experiment_notes,
            tags=experiment_tags,
        )
        try:
            # Build results JSON for compatibility with compare/gate
            results_json = {
                "run_id": report.run_id,
                "summary": summary,
                "results": [r.model_dump(mode="json") for r in report.results],
                "scores": [s.model_dump(mode="json") for s in report.scores],
            }

            # Build per-case scores for paired comparison
            # MetricScore has evaluation_id, need to map to test_case_id via EvalResult
            eval_id_to_case_id: dict[str, str] = {
                r.evaluation_id: r.test_case_id for r in report.results
            }
            per_case_scores: dict[str, dict[str, float]] = {}
            for score in report.scores:
                case_id = eval_id_to_case_id.get(score.evaluation_id)
                if case_id is None:
                    continue
                if case_id not in per_case_scores:
                    per_case_scores[case_id] = {}
                per_case_scores[case_id][score.metric_name] = score.score_value

            experiment_store.save(record, results_json, per_case_scores)
            click.echo(f"\nExperiment tracked: {record.run_id}")
        except RunDirectoryExistsError:
            click.echo(f"Warning: Experiment run ID collision: {record.run_id}", err=True)
        except OSError as e:
            # Never fail the run because of experiment tracking issues
            click.echo(f"Warning: Failed to write experiment record: {e}", err=True)

    output_path = config.get("output")
    if output_path:
        payload = {
            "run_id": report.run_id if report else run_config.run_id,
            "summary": summary,
            "results": [r.model_dump(mode="json") for r in report.results] if report else [],
            "scores": [s.model_dump(mode="json") for s in report.scores] if report else [],
        }
        Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        click.echo(f"\nFull results written to {output_path}")

    needs_dim_run = config.get("sqlite_output") or config.get("html_output")
    dim_run = None
    if needs_dim_run and report:
        dim_run = DimRun(
            run_id=report.run_id,
            project_name=run_config.project_name,
            dataset_name=test_cases[0].dataset_name if test_cases else "default",
            retriever_config=config["retriever"],
            generator_config=config["generator"],
            environment=config.get("environment", "local"),
        )

    sqlite_output = config.get("sqlite_output")
    if sqlite_output and dim_run and report:
        export_to_sqlite(sqlite_output, dim_run, test_cases, report)
        click.echo(f"Run appended to SQLite star schema at {sqlite_output}")

    html_output = config.get("html_output")
    if html_output and dim_run and report:
        written = generate_html_report(html_output, dim_run, test_cases, report)
        click.echo(f"HTML report written to {written}")


@cli.command()
@click.argument("docs_dir", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--output", "-o", default="test_set.json", help="Where to write the generated test set."
)
@click.option(
    "--judge",
    "judge_json",
    required=True,
    help='Judge config as JSON, e.g. \'{"provider": "anthropic", "model": "claude-haiku-4-5"}\'',
)
@click.option("--chunk-size", default=500, show_default=True, help="Words per chunk.")
@click.option(
    "--chunk-overlap",
    default=50,
    show_default=True,
    help="Overlapping words between consecutive chunks.",
)
@click.option(
    "--questions-per-chunk",
    default=1,
    show_default=True,
    help="How many questions to generate per chunk.",
)
@click.option("--max-concurrency", default=5, show_default=True, help="Concurrent judge calls.")
@click.option(
    "--query-types",
    default="standard",
    show_default=True,
    help="Comma-separated list of query types to generate: standard, adversarial, multi_hop, unanswerable",
)
def synthesize(
    docs_dir: str,
    output: str,
    judge_json: str,
    chunk_size: int,
    chunk_overlap: int,
    questions_per_chunk: int,
    max_concurrency: int,
    query_types: str,
) -> None:
    """Generate a synthetic test_set.json from a directory of .txt/.md documents.

    Example:
        rageval synthesize ./docs --judge '{"provider": "anthropic"}' --output test_set.json
        rageval synthesize ./docs --judge '{"provider": "anthropic"}' --query-types standard,adversarial,unanswerable --output test_set.json

    """
    try:
        judge_config = json.loads(judge_json)
    except json.JSONDecodeError as e:
        raise click.ClickException(f"--judge must be valid JSON: {e}") from None

    judge = _build_judge(judge_config)
    if judge is None:
        raise click.ClickException(
            "--judge config resolved to no judge - check the provider field."
        )

    documents = load_documents_from_dir(docs_dir)
    if not documents:
        raise click.ClickException(f"No .txt or .md files found in {docs_dir}")

    click.echo(f"Loaded {len(documents)} document(s) from {docs_dir}")
    click.echo(
        f"Chunking at {chunk_size} words (overlap {chunk_overlap}) and generating questions..."
    )

    try:
        # Parse comma-separated query types
        query_types_list = [qt.strip() for qt in query_types.split(",") if qt.strip()]
        if not query_types_list:
            query_types_list = ["standard"]  # fallback to default

        report = asyncio.run(
            synthesize_test_set(
                documents,
                judge,
                dataset_name="synthesized",  # explicit for clarity
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                questions_per_chunk=questions_per_chunk,
                max_concurrency=max_concurrency,
                query_types=query_types_list,
            )
        )
    except ValueError as e:
        # Chunking parameter validation (e.g. overlap >= chunk_size) -
        # a user config mistake, not a bug, so no traceback needed.
        raise click.ClickException(str(e)) from None

    if not report.test_cases:
        raise click.ClickException(
            f"Synthesis produced zero test cases ({len(report.errors)} chunk(s) failed). "
            f"First error: {report.errors[0] if report.errors else 'unknown'}"
        )

    payload = [tc.model_dump(mode="json") for tc in report.test_cases]
    Path(output).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    click.echo(
        f"\nGenerated {len(report.test_cases)} test case(s), {len(report.errors)} chunk(s) failed"
    )
    click.echo(f"Written to {output}")
    if report.errors:
        click.echo("\nFailed chunks:")
        for err in report.errors:
            click.echo(f"  {err}")


# ---------------------------------------------------------------------------
# Trajectory metric name -> instance resolution
# ---------------------------------------------------------------------------

_TRAJECTORY_METRICS: dict[str, type[TrajectoryMetric]] = {
    "tool_selection_recall": ToolSelectionRecall,
    "tool_selection_precision": ToolSelectionPrecision,
    "tool_call_order_correctness": ToolCallOrderCorrectness,
}


def _build_trajectory_metric(name: str) -> TrajectoryMetric:
    name = name.strip().lower()
    if name in _TRAJECTORY_METRICS:
        return _TRAJECTORY_METRICS[name]()
    raise click.ClickException(
        f"Unknown trajectory metric '{name}'. Available: {', '.join(_TRAJECTORY_METRICS.keys())}"
    )


@cli.command(name="run-trajectory")
@click.argument("config_path", type=click.Path(exists=True))
def run_trajectory(config_path: str) -> None:
    """Run an agentic trajectory evaluation from a YAML or JSON config file.

    Config format:
        dataset: trajectory_test_set.json
        agent: my_module:my_agent          # "module.path:attribute"
        metrics: [tool_selection_recall, tool_selection_precision, tool_call_order_correctness]
        max_concurrency: 8
        output: results.json               # optional, raw per-row dump

    Unlike `run`, there's no separate retriever/generator - `agent`
    resolves to a function/AgentAdapter that takes a query and returns
    the full (tool_calls, final_answer) trajectory in one call, since
    the tool-calling loop is internal to the agent itself.
    """
    config = _load_config(config_path)

    required = ["dataset", "agent", "metrics"]
    missing = [k for k in required if k not in config]
    if missing:
        raise click.ClickException(f"Config is missing required field(s): {', '.join(missing)}")

    test_cases = load_trajectory_dataset(config["dataset"])
    agent = _resolve_agent(config["agent"])
    metrics = [_build_trajectory_metric(name) for name in config["metrics"]]

    run_config = TrajectoryRunConfig(
        run_id=f"run-{Path(config_path).stem}",
        project_name=config.get("project_name", "default"),
        max_concurrency=config.get("max_concurrency", 8),
    )

    click.echo(f"Running {len(test_cases)} test cases with {len(metrics)} metrics...")
    try:
        with click.progressbar(length=len(test_cases), label="Evaluating") as bar:
            report = asyncio.run(
                run_trajectory_evaluation(
                    test_cases,
                    agent,
                    metrics,
                    run_config,
                    on_progress=lambda: bar.update(1),
                )
            )
    except Exception as e:  # noqa: BLE001 - intentionally broad, mirrors `run`'s error wrapping
        raise click.ClickException(f"Evaluation failed: {type(e).__name__}: {e}") from None

    num_errors = sum(1 for r in report.results if r.error is not None)
    summary = _summarize(report.scores, len(report.results), num_errors)
    _print_summary(summary, len(report.results), num_errors)
    _write_github_step_summary(summary, len(report.results), num_errors)

    output_path = config.get("output")
    if output_path:
        payload = {
            "run_id": report.run_id,
            "summary": summary,
            "results": [r.model_dump(mode="json") for r in report.results],
            "scores": [s.model_dump(mode="json") for s in report.scores],
        }
        Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        click.echo(f"\nFull results written to {output_path}")


@cli.group(name="metrics")
def metrics_group() -> None:
    """Commands for listing and inspecting available metrics."""


@metrics_group.command(name="list")
@click.option(
    "--kind",
    "-k",
    type=click.Choice(["retrieval", "generation", "local_ml", "agentic", "custom"]),
    help="Filter metrics by kind/category.",
)
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(["table", "json", "names"]),
    default="table",
    show_default=True,
    help="Output format: table (default), json, or names (one per line).",
)
def metrics_list(kind: str | None, output_format: str) -> None:
    """List all available metrics with their metadata.

    By default outputs a formatted table. Use --format json for machine-readable
    output or --format names for a simple list of metric names.
    """
    # Ensure stdout can handle UTF-8 (e.g., emojis) on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    metrics = list_metrics_with_metadata()

    # Filter by kind if specified
    if kind:
        metrics = [m for m in metrics if m.kind == kind]

    if not metrics:
        click.echo("No metrics found.")
        return

    if output_format == "names":
        for m in metrics:
            click.echo(m.name)
        return

    if output_format == "json":
        import json

        data = [
            {
                "name": m.name,
                "kind": m.kind,
                "requires_ground_truth": m.requires_ground_truth,
                "requires_expected_doc_ids": m.requires_expected_doc_ids,
                "requires_judge": m.requires_judge,
                "requires_embeddings": m.requires_embeddings,
                "description": m.description,
                "aliases": list(m.aliases),
                "parameters": list(m.parameters),
            }
            for m in metrics
        ]
        click.echo(json.dumps(data, indent=2))
        return

    # Default: table format
    # Calculate column widths
    name_width = max(len(m.name) for m in metrics) + 2
    kind_width = max(len(m.kind) for m in metrics) + 2
    # requirements columns: gt, ed, j, e (abbreviated)
    req_width = 3

    header = (
        f"{'Name'.ljust(name_width)}"
        f"{'Kind'.ljust(kind_width)}"
        f"{'GT'.ljust(req_width)}"
        f"{'ED'.ljust(req_width)}"
        f"{'J'.ljust(req_width)}"
        f"{'E'.ljust(req_width)}"
        f"Description"
    )
    click.echo(header)
    click.echo("-" * len(header))

    for m in metrics:
        gt = "✓" if m.requires_ground_truth else ""
        ed = "✓" if m.requires_expected_doc_ids else ""
        j = "✓" if m.requires_judge else ""
        e = "✓" if m.requires_embeddings else ""

        # Truncate description if too long for terminal
        desc = m.description
        max_desc_len = 80
        if len(desc) > max_desc_len:
            desc = desc[:max_desc_len - 3] + "..."

        row = (
            f"{m.name.ljust(name_width)}"
            f"{m.kind.ljust(kind_width)}"
            f"{gt.ljust(req_width)}"
            f"{ed.ljust(req_width)}"
            f"{j.ljust(req_width)}"
            f"{e.ljust(req_width)}"
            f"{desc}"
        )
        click.echo(row)

    # Legend
    click.echo()
    click.echo("Legend: GT=requires ground truth, ED=requires expected doc IDs, J=requires judge, E=requires embeddings")


@cli.command()
@click.argument("results_a_path", type=click.Path(exists=True))
@click.argument("results_b_path", type=click.Path(exists=True))
@click.option(
    "--output", "-o", type=click.Path(), help="Write markdown table to FILE instead of stdout."
)
@click.option(
    "--threshold",
    "-t",
    default=0.02,
    show_default=True,
    help="Threshold for considering a change as improvement/regression.",
)
@click.option(
    "--with-significance/--no-with-significance",
    default=False,
    show_default=True,
    help="Include statistical significance testing in comparison.",
)
def compare(
    results_a_path: str,
    results_b_path: str,
    output: str | None,
    threshold: float,
    with_significance: bool,
) -> None:
    """Compare two ragscore result files and output a markdown table of metric differences."""
    # Ensure stdout can handle UTF-8 (e.g., emojis) on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        with open(results_a_path, encoding="utf-8") as f:
            data_a = json.load(f)
        with open(results_b_path, encoding="utf-8") as f:
            data_b = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise click.ClickException(f"Failed to read or parse JSON file: {e}") from None

    # Validate the expected structure
    for label, data in [("A", data_a), ("B", data_b)]:
        if not isinstance(data, dict):
            raise click.ClickException(f"Results file {label} does not contain a JSON object.")
        if "summary" not in data or not isinstance(data["summary"], dict):
            raise click.ClickException(
                f"Results file {label} is missing or has invalid 'summary' field."
            )
        if with_significance and ("scores" not in data or not isinstance(data["scores"], list)):
            raise click.ClickException(
                f"Results file {label} is missing or has invalid 'scores' field (required for --with-significance)."
            )

    summary_a = data_a["summary"]
    summary_b = data_b["summary"]
    scores_a = data_a.get("scores", []) if with_significance else []
    scores_b = data_b.get("scores", []) if with_significance else []

    # Get all unique metric names from both summaries
    all_metrics = set(summary_a.keys()) | set(summary_b.keys())

    # Prepare rows for the markdown table
    rows = []
    for metric in sorted(all_metrics):
        val_a = summary_a.get(metric)
        val_b = summary_b.get(metric)

        # Format values or N/A
        str_a = f"{val_a:.3f}" if val_a is not None else "N/A"
        str_b = f"{val_b:.3f}" if val_b is not None else "N/A"

        # Compute delta if both present
        if val_a is not None and val_b is not None:
            delta = val_b - val_a
            if delta >= threshold:
                delta_str = f"+{delta:.3f} ✅"
            elif delta <= -threshold:
                delta_str = f"{delta:.3f} ⚠️"
            else:
                delta_str = f"{delta:+.3f}"
        else:
            delta_str = "N/A"

        # Add significance information if requested
        if with_significance:
            # Extract scores for this metric from both runs
            metric_scores_a = stats.extract_metric_scores({"scores": scores_a}, metric)
            metric_scores_b = stats.extract_metric_scores({"scores": scores_b}, metric)

            # Perform significance test
            significance_result = stats.test_significance(
                metric_scores_a,
                metric_scores_b,
                alpha=0.05,  # Default significance level for compare
            )

            p_value = significance_result["p_value"]
            method = significance_result["method"]
            significant = significance_result["significant"]

            if p_value is not None:
                stat_info = f"p={p_value:.4f}"
                significance_indicator = "🔬" if significant else "📊"
            else:
                stat_info = f"method={method}"
                significance_indicator = "📊"

            # Combine delta and significance info
            if val_a is not None and val_b is not None:
                delta_str = f"{delta_str} {significance_indicator} [{stat_info}]"
            else:
                delta_str = f"{delta_str} [{stat_info}]"

        rows.append((metric, str_a, str_b, delta_str))

    # Build markdown table
    lines = [
        "| Metric | main | This PR | Delta |",
        "|---|---|---|---|",
    ]
    for metric, a, b, d in rows:
        lines.append(f"| {metric} | {a} | {b} | {d} |")

    table = "\n".join(lines)

    if output:
        try:
            Path(output).write_text(table + "\n", encoding="utf-8")
            click.echo(f"Comparison table written to {output}")
        except OSError as e:
            raise click.ClickException(f"Failed to write output file: {e}") from None
    else:
        click.echo(table)


@cli.command()
@click.argument("results_path", type=click.Path(exists=True))
@click.argument("baseline_path", type=click.Path(exists=True))
@click.option(
    "--min-score",
    multiple=True,
    type=str,
    help="Minimum score required for a metric (format: --min-score metric=value). Repeatable.",
)
@click.option(
    "--max-regression",
    multiple=True,
    type=str,
    help="Maximum allowed regression for a metric (format: --max-regression metric=value). Repeatable.",
)
@click.option(
    "--max-regression-significant",
    multiple=True,
    type=str,
    help="Maximum allowed significant regression for a metric (format: --max-regression-significant metric=value). Repeatable.",
)
@click.option(
    "--significance-level",
    "-s",
    default=0.05,
    show_default=True,
    help="Significance level for statistical tests (default: 0.05).",
)
@click.option(
    "--gate-config",
    type=click.Path(exists=True),
    help="Path to a JSON or YAML file containing gate configuration.",
)
@click.option(
    "--output", "-o", type=click.Path(), help="Write markdown table to FILE instead of stdout."
)
def gate(
    results_path: str,
    baseline_path: str,
    min_score: tuple[str, ...],
    max_regression: tuple[str, ...],
    max_regression_significant: tuple[str, ...],
    significance_level: float,
    gate_config: str | None,
    output: str | None,
) -> None:
    """Evaluate quality gates: fail the build if metrics regress past defined thresholds.

    RESULTS_PATH: JSON file containing the current run's results (same format as `rageval run --output`).
    BASELINE_PATH: JSON file containing the baseline run's results to compare against.

    Gate rules can be specified via inline flags (--min-score, --max-regression) or a config file.
    Inline flags override the config file if both are provided for the same metric.
    Exit code 0 if all gates pass, 1 if any gate fails.
    """
    # Ensure stdout can handle UTF-8 (e.g., emojis) on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # Load the results files
    try:
        with open(results_path, encoding="utf-8") as f:
            results_data = json.load(f)
        with open(baseline_path, encoding="utf-8") as f:
            baseline_data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise click.ClickException(f"Failed to read or parse JSON file: {e}") from None

    # Validate the expected structure
    for label, data in [("results", results_path), ("baseline", baseline_path)]:
        data_dict = results_data if label == "results" else baseline_data
        if not isinstance(data_dict, dict):
            raise click.ClickException(f"{label.capitalize()} file does not contain a JSON object.")
        if "summary" not in data_dict or not isinstance(data_dict["summary"], dict):
            raise click.ClickException(
                f"{label.capitalize()} file is missing or has invalid 'summary' field."
            )
        if "scores" not in data_dict or not isinstance(data_dict["scores"], list):
            raise click.ClickException(
                f"{label.capitalize()} file is missing or has invalid 'scores' field."
            )

    results_summary = results_data["summary"]
    baseline_summary = baseline_data["summary"]
    results_scores = results_data["scores"]
    baseline_scores = baseline_data["scores"]

    # Parse gate configuration from file and inline flags
    gate_rules = {"min_score": {}, "max_regression": {}, "max_regression_significant": {}}

    # Load gate config file if provided
    if gate_config:
        # Build tuple of exceptions to catch
        exc_types = (json.JSONDecodeError, click.ClickException)
        if yaml is not None:
            exc_types = exc_types + (yaml.YAMLError,)
        try:
            config_data = _load_config(gate_config)
            if not isinstance(config_data, dict):
                raise click.ClickException("Gate config file must contain a JSON object.")
            # Extract min_score, max_regression, and max_regression_significant sections if present
            if "min_score" in config_data and isinstance(config_data["min_score"], dict):
                gate_rules["min_score"].update(config_data["min_score"])
            if "max_regression" in config_data and isinstance(config_data["max_regression"], dict):
                gate_rules["max_regression"].update(config_data["max_regression"])
            if "max_regression_significant" in config_data and isinstance(
                config_data["max_regression_significant"], dict
            ):
                gate_rules["max_regression_significant"].update(
                    config_data["max_regression_significant"]
                )
        except exc_types as e:
            if isinstance(e, click.ClickException):
                raise
            if isinstance(e, json.JSONDecodeError):
                raise click.ClickException(
                    f"Failed to parse gate config file (invalid JSON): {e}"
                ) from None
            if yaml is not None and isinstance(e, yaml.YAMLError):
                raise click.ClickException(
                    f"Failed to parse gate config file (invalid YAML): {e}"
                ) from None

    # Process inline flags (they override the config file)
    for item in min_score:
        try:
            metric, value_str = item.split("=", 1)
            value = float(value_str)
            gate_rules["min_score"][metric] = value
        except ValueError:
            raise click.ClickException(
                f"Invalid --min-score format: '{item}'. Expected format: metric=value"
            )
    for item in max_regression:
        try:
            metric, value_str = item.split("=", 1)
            value = float(value_str)
            gate_rules["max_regression"][metric] = value
        except ValueError:
            raise click.ClickException(
                f"Invalid --max-regression format: '{item}'. Expected format: metric=value"
            )
    for item in max_regression_significant:
        try:
            metric, value_str = item.split("=", 1)
            value = float(value_str)
            gate_rules["max_regression_significant"][metric] = value
        except ValueError:
            raise click.ClickException(
                f"Invalid --max-regression-significant format: '{item}'. Expected format: metric=value"
            )

    # If no rules configured, exit with message
    if (
        not gate_rules["min_score"]
        and not gate_rules["max_regression"]
        and not gate_rules["max_regression_significant"]
    ):
        click.echo("No quality gates configured. Exiting with status 0.")
        if output:
            Path(output).write_text("No quality gates configured.\n", encoding="utf-8")
        return  # exit code 0 implicitly

    # Prepare table rows
    rows = []
    all_passed = True

    # Helper to add a row
    def add_row(
        metric: str,
        rule_type: str,
        rule_value: float,
        current_val: float | None,
        baseline_val: float | None,
        passed: bool,
    ):
        nonlocal all_passed
        print(f"DEBUG add_row: metric={metric}, passed={passed}, all_passed before={all_passed}", file=sys.stderr)
        if not passed:
            all_passed = False
        print(f"DEBUG add_row: all_passed after={all_passed}", file=sys.stderr)
        # Format values
        current_str = f"{current_val:.3f}" if current_val is not None else "N/A"
        if rule_type == "min_score":
            threshold_str = f">= {rule_value:.3f}"
        else:  # max_regression
            threshold_str = f"<= {rule_value:.3f} (baseline - current)"
        # For max_regression, we show the baseline value as reference
        baseline_str = f"{baseline_val:.3f}" if baseline_val is not None else "N/A"
        rows.append(
            (
                metric,
                rule_type,
                current_str,
                threshold_str,
                baseline_str,
                "PASS" if passed else "FAIL",
            )
        )

    # Helper to add a row with significance information
    def add_row_with_significance(
        metric: str,
        rule_type: str,
        rule_value: float,
        current_val: float | None,
        baseline_val: float | None,
        passed: bool,
        regression: float | None,
        significance_status: str,
        stat_info: str,
    ):
        nonlocal all_passed
        if not passed:
            all_passed = False
        # Format values
        current_str = f"{current_val:.3f}" if current_val is not None else "N/A"
        baseline_str = f"{baseline_val:.3f}" if baseline_val is not None else "N/A"

        if rule_type == "min_score":
            threshold_str = f">= {rule_value:.3f}"
        else:  # max_regression or max_regression_significant
            threshold_str = f"<= {rule_value:.3f} (baseline - current)"

        # Format regression value
        regression_str = f"{regression:.3f}" if regression is not None else "N/A"

        # For significant regression test, we show additional info
        extra_info = f"{significance_status} ({stat_info})"

        rows.append(
            (
                metric,
                rule_type,
                current_str,
                threshold_str,
                baseline_str,
                regression_str,
                extra_info,
                "PASS" if passed else "FAIL",
            )
        )

    # Evaluate min_score rules
    for metric, threshold in gate_rules["min_score"].items():
        current_val = results_summary.get(metric)
        if current_val is None:
            add_row(metric, "min_score", threshold, None, None, False)
        else:
            passed = current_val >= threshold
            add_row(metric, "min_score", threshold, current_val, None, passed)

    # Evaluate max_regression rules
    for metric, max_reg in gate_rules["max_regression"].items():
        current_val = results_summary.get(metric)
        baseline_val = baseline_summary.get(metric)
        if current_val is None or baseline_val is None:
            add_row(metric, "max_regression", max_reg, current_val, baseline_val, False)
        else:
            regression = baseline_val - current_val  # positive if current is worse
            passed = regression <= max_reg  # regression must be <= max allowed
            add_row(metric, "max_regression", max_reg, current_val, baseline_val, passed)

    # Evaluate max_regression_significant rules
    for metric, max_reg in gate_rules["max_regression_significant"].items():
        # Extract individual scores for this metric from both runs
        baseline_metric_scores = stats.extract_metric_scores({"scores": baseline_scores}, metric)
        current_metric_scores = stats.extract_metric_scores({"scores": results_scores}, metric)

        # Perform significance test
        significance_result = stats.test_significance(
            baseline_metric_scores, current_metric_scores, alpha=significance_level
        )

        baseline_mean = significance_result["baseline_mean"]
        current_mean = significance_result["current_mean"]
        p_value = significance_result["p_value"]
        significant = significance_result["significant"]
        method = significance_result["method"]

        # Calculate regression (baseline - current, so positive means current is worse)
        regression = (
            baseline_mean - current_mean
            if baseline_mean is not None and current_mean is not None
            else None
        )

        # Determine if gate passes:
        # Fail ONLY if BOTH conditions are met:
        # 1. Regression exceeds threshold (regression > max_reg)
        # 2. Difference is statistically significant (significant == True)
        if regression is None:
            passed = False
            significance_status = "missing data"
        elif regression > max_reg and significant:
            # Regression exceeds threshold AND is statistically significant -> FAIL
            passed = False
            significance_status = "significant"
        else:
            # Either:
            # - Regression is within threshold (regression <= max_reg) -> PASS
            # - Regression exceeds threshold but is NOT significant -> PASS
            # - Missing data -> already handled above
            passed = True
            if regression is None:
                significance_status = "missing data"
            elif regression > max_reg:
                significance_status = "not significant"
            else:
                significance_status = "within threshold"

        # Format the additional info for display
        if p_value is not None:
            stat_info = f"p={p_value:.4f}"
        else:
            stat_info = f"method={method}"

        add_row_with_significance(
            metric,
            "max_regression_significant",
            max_reg,
            current_mean,
            baseline_mean,
            passed,
            regression,
            significance_status,
            stat_info,
        )

    # Build markdown table
    # Check if we have any significance rows (they have 8 elements instead of 6)
    has_significance_rows = len(rows) > 0 and len(rows[0]) == 8

    if has_significance_rows:
        lines = [
            "| Metric | Rule | Current Value | Threshold | Baseline Value | Regression | Info | Pass/Fail |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for (
            metric,
            rule,
            current_str,
            threshold_str,
            baseline_str,
            regression_str,
            extra_info,
            result,
        ) in rows:
            lines.append(
                f"| {metric} | {rule} | {current_str} | {threshold_str} | {baseline_str} | {regression_str} | {extra_info} | {result} |"
            )
    else:
        lines = [
            "| Metric | Rule | Current Value | Threshold | Baseline Value | Pass/Fail |",
            "|---|---|---|---|---|---|",
        ]
        for metric, rule, current_str, threshold_str, baseline_str, result in rows:
            lines.append(
                f"| {metric} | {rule} | {current_str} | {threshold_str} | {baseline_str} | {result} |"
            )

    table = "\n".join(lines)

    if output:
        try:
            Path(output).write_text(table + "\n", encoding="utf-8")
            click.echo(f"Gate evaluation table written to {output}")
        except OSError as e:
            raise click.ClickException(f"Failed to write output file: {e}") from None
    else:
        click.echo(table)

    # Exit with appropriate code
    # We need to exit 2 if any gate failed, 0 if all passed
    if not all_passed:
        sys.exit(2)
    sys.exit(0)


# ---------------------------------------------------------------------------
# Experiment runs commands
# ---------------------------------------------------------------------------


@cli.group(name="runs")
def runs_group() -> None:
    """Manage tracked experiment runs."""


@runs_group.command(name="list")
@click.option(
    "--project", "-p", "project_name", help="Filter runs by project name."
)
@click.option(
    "--limit", "-l", type=int, help="Maximum number of runs to show."
)
@click.option(
    "--dir", "store_dir", type=click.Path(file_okay=False), help="Experiment store directory."
)
@click.option(
    "--json", "output_json", is_flag=True, help="Output as JSON instead of table."
)
def runs_list(
    project_name: str | None,
    limit: int | None,
    store_dir: str | None,
    output_json: bool,
) -> None:
    """List tracked experiment runs, newest first."""
    store = ExperimentStore(base_path=store_dir) if store_dir else ExperimentStore()
    runs = store.list(project_name=project_name, limit=limit)

    if output_json:
        click.echo(json.dumps([r.model_dump(mode="json") for r in runs], indent=2))
        return

    if not runs:
        click.echo("No runs found.")
        return

    # Table output
    click.echo(f"{'Run ID'.ljust(30)} {'Project'.ljust(20)} {'Date'.ljust(20)} {'Dataset'.ljust(20)} {'Status'.ljust(10)} {'Metrics'}")
    click.echo("-" * 120)
    for r in runs:
        date_str = r.created_at.strftime("%Y-%m-%d %H:%M:%S")
        dataset_str = r.dataset.name[:18] if len(r.dataset.name) > 18 else r.dataset.name
        metrics_str = ", ".join(r.aggregates.keys())
        if len(metrics_str) > 40:
            metrics_str = metrics_str[:37] + "..."
        click.echo(
            f"{r.run_id.ljust(30)} {r.project_name.ljust(20)} {date_str.ljust(20)} "
            f"{dataset_str.ljust(20)} {r.status.ljust(10)} {metrics_str}"
        )


@runs_group.command(name="show")
@click.argument("run_id")
@click.option(
    "--dir", "store_dir", type=click.Path(file_okay=False), help="Experiment store directory."
)
@click.option(
    "--json", "output_json", is_flag=True, help="Output full record as JSON."
)
def runs_show(
    run_id: str,
    store_dir: str | None,
    output_json: bool,
) -> None:
    """Show details of a tracked experiment run."""
    # Validate run_id early to prevent path traversal and give clean errors
    try:
        from rag_score.experiments.storage import validate_run_id
        validate_run_id(run_id)
    except ValueError as e:
        raise click.ClickException(str(e)) from None

    store = ExperimentStore(base_path=store_dir) if store_dir else ExperimentStore()

    try:
        record = store.load(run_id)
    except FileNotFoundError:
        raise click.ClickException(f"Run not found: {run_id}") from None
    except (json.JSONDecodeError, ValueError) as e:
        raise click.ClickException(f"Failed to load run {run_id}: {e}") from None

    # Check schema version
    if record.schema_version > 1:
        click.echo(
            f"Warning: This run uses schema version {record.schema_version} "
            f"which is newer than the current version (1). Some fields may not be displayed.",
            err=True,
        )

    if output_json:
        click.echo(json.dumps(record.model_dump(mode="json"), indent=2))
        return

    # Human-readable summary
    click.echo(f"Run ID:       {record.run_id}")
    click.echo(f"Project:      {record.project_name}")
    click.echo(f"Status:       {record.status}")
    click.echo(f"Created:      {record.created_at.isoformat()}")
    click.echo(f"Duration:     {record.duration_seconds:.1f}s" if record.duration_seconds else "Duration:     unknown")
    click.echo(f"Dataset:      {record.dataset.name} (v{record.dataset.version})")
    click.echo(f"  Cases:      {record.dataset.case_count}")
    click.echo(f"  Hash:       {record.dataset.content_hash[:16]}...")
    click.echo(f"  Path:       {record.dataset.path}")
    click.echo(f"  Inferred:   {record.dataset.inferred}")
    click.echo("Environment:")
    click.echo(f"  rag-score:  {record.environment.rag_score_version}")
    click.echo(f"  Python:     {record.environment.python_version}")
    click.echo(f"  Platform:   {record.environment.platform}")
    if record.environment.git_commit:
        click.echo(f"  Git commit: {record.environment.git_commit}")
    if record.judge_info:
        click.echo(f"Judge:        {record.judge_info.provider} / {record.judge_info.model}")
    if record.seed is not None:
        click.echo(f"Seed:         {record.seed}")
    if record.notes:
        click.echo(f"Notes:        {record.notes}")
    if record.tags:
        click.echo(f"Tags:         {', '.join(record.tags)}")

    click.echo("\nMetrics:")
    for metric_name, agg in record.aggregates.items():
        mean_str = f"{agg.mean:.3f}" if agg.mean is not None else "N/A"
        click.echo(f"  {metric_name}: mean={mean_str}, scored={agg.scored_count}, errors={agg.error_count}")

    perf = record.performance
    click.echo("\nPerformance:")
    if perf.latency_mean_ms is not None:
        click.echo(f"  Latency:  mean={perf.latency_mean_ms:.0f}ms, p50={perf.latency_p50_ms:.0f}ms, p95={perf.latency_p95_ms:.0f}ms")
    else:
        click.echo("  Latency:  N/A")
    if perf.total_tokens is not None:
        click.echo(f"  Tokens:   {perf.total_tokens:,} ({'estimated' if perf.total_tokens_estimated else 'measured'})")
    else:
        click.echo("  Tokens:   N/A")
    if perf.total_cost_usd is not None:
        click.echo(f"  Cost:     ${perf.total_cost_usd:.4f} ({'estimated' if perf.total_cost_estimated else 'measured'})")
    else:
        click.echo("  Cost:     N/A")
    click.echo(f"  Retries:  {perf.total_retries}")

    # Config snapshot (truncated for readability)
    click.echo("\nConfig (redacted):")
    config_str = json.dumps(record.config_snapshot, indent=2)
    if len(config_str) > 2000:
        config_str = config_str[:2000] + "\n... [truncated]"
    click.echo(config_str)


@runs_group.command(name="compare")
@click.argument("run_a")
@click.argument("run_b")
@click.option(
    "--dir", "store_dir", type=click.Path(file_okay=False), help="Experiment store directory."
)
@click.option(
    "--json", "output_json", is_flag=True, help="Output full comparison as JSON."
)
@click.option(
    "--metric",
    "-m",
    "metrics_filter",
    multiple=True,
    help="Filter to specific metric names (repeatable).",
)
@click.option(
    "--allow-different-datasets",
    is_flag=True,
    help="Proceed even if dataset content hashes differ.",
)
@click.option(
    "--confidence",
    default=0.95,
    show_default=True,
    help="Confidence level for bootstrap CI (default: 0.95).",
)
@click.option(
    "--n-bootstrap",
    default=10_000,
    show_default=True,
    help="Bootstrap resamples for CI (default: 10000).",
)
@click.option(
    "--n-permutation",
    default=10_000,
    show_default=True,
    help="Permutation test resamples for n > 20 (default: 10000).",
)
@click.option(
    "--seed",
    default=42,
    show_default=True,
    help="Random seed for reproducibility (default: 42).",
)
@click.option(
    "--max-regression",
    multiple=True,
    help="Max allowed regression (delta B-A >= threshold). Format: metric=value (e.g., --max-regression faithfulness=-0.02). Repeatable.",
)
@click.option(
    "--min-improvement",
    multiple=True,
    help="Min required improvement (delta B-A >= threshold). Format: metric=value (e.g., --min-improvement precision_at_5=0.02). Repeatable.",
)
@click.option(
    "--require-significance",
    is_flag=True,
    help="Only count constraint violations if Holm-adjusted p < alpha.",
)
@click.option(
    "--alpha",
    default=0.05,
    show_default=True,
    help="Significance level for constraints (default: 0.05).",
)
@click.option(
    "--output", "-o", type=click.Path(), help="Write markdown table to FILE instead of stdout."
)
def runs_compare(
    run_a: str,
    run_b: str,
    store_dir: str | None,
    output_json: bool,
    metrics_filter: tuple[str, ...],
    allow_different_datasets: bool,
    confidence: float,
    n_bootstrap: int,
    n_permutation: int,
    seed: int,
    max_regression: tuple[str, ...],
    min_improvement: tuple[str, ...],
    require_significance: bool,
    alpha: float,
    output: str | None,
) -> None:
    """Compare two tracked experiment runs with statistical analysis.

    RUN_A: Baseline run ID (from `rageval runs list`).
    RUN_B: Candidate run ID (from `rageval runs list`).

    Performs paired analysis when per-case scores are available,
    falling back to aggregate-only comparison otherwise.
    """
    # Validate run IDs early (path traversal protection)
    try:
        validate_run_id(run_a)
        validate_run_id(run_b)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)

    if run_a == run_b:
        click.echo("Error: Cannot compare a run with itself", err=True)
        sys.exit(2)

    # Parse constraint dicts
    max_reg_dict: dict[str, float] = {}
    for item in max_regression:
        try:
            metric, value_str = item.split("=", 1)
            max_reg_dict[metric] = float(value_str)
        except ValueError:
            click.echo(
                f"Error: Invalid --max-regression format: '{item}'. Expected format: metric=value",
                err=True,
            )
            sys.exit(2)

    min_imp_dict: dict[str, float] = {}
    for item in min_improvement:
        try:
            metric, value_str = item.split("=", 1)
            min_imp_dict[metric] = float(value_str)
        except ValueError:
            click.echo(
                f"Error: Invalid --min-improvement format: '{item}'. Expected format: metric=value",
                err=True,
            )
            sys.exit(2)

    # Ensure stdout can handle UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # Initialize store
    store = ExperimentStore(base_path=store_dir) if store_dir else ExperimentStore()

    # Run comparison
    try:
        result = compare_runs(
            run_a_id=run_a,
            run_b_id=run_b,
            store=store,
            metrics_filter=list(metrics_filter) if metrics_filter else None,
            allow_different_datasets=allow_different_datasets,
            confidence=confidence,
            n_bootstrap=n_bootstrap,
            n_permutation=n_permutation,
            seed=seed,
            max_regression=max_reg_dict if max_reg_dict else None,
            min_improvement=min_imp_dict if min_imp_dict else None,
            require_significance=require_significance,
            alpha=alpha,
        )
    except ValueError as e:
        if output_json:
            import json as _json
            error_obj = {
                "schema_version": 1,
                "error": "comparison_error",
                "message": str(e),
            }
            click.echo(_json.dumps(error_obj, separators=(",", ":"), allow_nan=False))
        else:
            click.echo(f"Error: {e}", err=True)
        sys.exit(2)

    # Output
    if output_json:
        click.echo(result.to_json_string())
    else:
        table = format_comparison_table(result)
        if output:
            try:
                Path(output).write_text(table + "\n", encoding="utf-8")
                click.echo(f"Comparison table written to {output}")
            except OSError as e:
                raise click.ClickException(f"Failed to write output file: {e}") from None
        else:
            click.echo(table)

    # Exit codes for constraint checking
    # 0 = constraints met, 1 = violated, 2 = invalid input/incompatible
    if max_reg_dict or min_imp_dict:
        if not result.compatible and result.compatibility_errors:
            sys.exit(2)
        if result.constraint_errors:
            sys.exit(2)
        if not result.constraints_passed:
            sys.exit(1)
        sys.exit(0)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()


# Register benchmark command group
cli.add_command(benchmark_group)
# Register runs command group
cli.add_command(runs_group)
