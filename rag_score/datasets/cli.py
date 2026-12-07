"""Benchmark dataset CLI commands.

Experimental: API may change without notice.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import click
from click import ClickException

from rag_score.datasets.loader import load_benchmark_dataset
from rag_score.datasets.models import KNOWN_DIFFICULTY_CATEGORIES
from rag_score.datasets.saver import save_benchmark_dataset
from rag_score.datasets.split import split_dataset, verify_split
from rag_score.datasets.validation import validate_file


@click.group(name="benchmark")
def benchmark_group() -> None:
    """Benchmark dataset utilities (Experimental)."""


@benchmark_group.command(name="validate")
@click.argument("file", type=click.Path(exists=True, path_type=Path))
@click.option("--strict", is_flag=True, help="Treat warnings as errors (exit 1)")
@click.pass_context
def validate_cmd(ctx: click.Context, file: Path, strict: bool) -> None:
    """Validate a benchmark dataset file.

    Exits 0 on success (no errors), 1 on validation errors.
    With --strict, exits 1 on warnings too.
    """
    # Capture warnings from loader (e.g., legacy format warning)
    loader_warnings: list[str] = []
    report = None
    load_error: Exception | None = None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            report = validate_file(file)
        except (ValueError, TypeError, OSError) as e:
            load_error = e
        for warning in w:
            loader_warnings.append(str(warning.message))

    # Print report
    click.echo(f"Validating: {file}")

    if load_error:
        # Loading failed (e.g., Pydantic validation error during model_validate)
        click.echo("\nErrors:", err=True)
        click.echo(f"  - {load_error}", err=True)
        click.echo("\nValidation FAILED: 1 error(s)", err=True)
        ctx.exit(1)

    # report is guaranteed to be not None here because load_error would have exited
    assert report is not None
    click.echo(f"Cases: {report.case_count}")

    if report.errors:
        click.echo("\nErrors:", err=True)
        for err in report.errors:
            click.echo(f"  - {err}", err=True)

    # Combine validation warnings and loader warnings
    all_warnings = report.warnings + loader_warnings
    if all_warnings:
        click.echo("\nWarnings:")
        for warn in all_warnings:
            click.echo(f"  - {warn}")

    if report.errors:
        click.echo(f"\nValidation FAILED: {len(report.errors)} error(s)", err=True)
        ctx.exit(1)

    if strict and all_warnings:
        click.echo(f"\nValidation FAILED (strict): {len(all_warnings)} warning(s)", err=True)
        ctx.exit(1)

    click.echo("\nValidation PASSED")


@benchmark_group.command(name="info")
@click.argument("file", type=click.Path(exists=True, path_type=Path))
def info_cmd(file: Path) -> None:
    """Show dataset information."""
    dataset = load_benchmark_dataset(file)

    click.echo(f"File: {file}")
    click.echo(f"Name: {dataset.name}")
    click.echo(f"Version: {dataset.version}")
    click.echo(f"Schema version: {dataset.schema_version}")
    click.echo(f"Description: {dataset.description or '(none)'}")
    click.echo(f"License/Source: {dataset.license or '(none)'}")
    click.echo(f"Tags: {', '.join(dataset.tags) if dataset.tags else '(none)'}")
    click.echo(f"Cases: {len(dataset.cases)}")
    click.echo(f"Hash (full): {dataset.compute_hash()}")
    click.echo(f"Hash (prefix): {dataset.compute_hash()[:16]}")

    diff_counts = dataset.get_difficulty_counts()
    if diff_counts:
        click.echo("\nDifficulty categories:")
        for cat, count in sorted(diff_counts.items()):
            marker = " *" if cat not in KNOWN_DIFFICULTY_CATEGORIES else ""
            click.echo(f"  {cat}: {count}{marker}")

    if dataset.metadata:
        click.echo(f"\nDataset metadata: {dataset.metadata}")


@benchmark_group.command(name="split")
@click.argument("file", type=click.Path(exists=True, path_type=Path))
@click.option("--ratio", type=float, default=0.8, show_default=True, help="Train ratio (0 < ratio < 1)")
@click.option("--seed", type=int, default=42, show_default=True, help="Random seed for deterministic split")
@click.option("--stratify-by", type=click.Choice(["difficulty_category"]), default="difficulty_category", show_default=True, help="Field to stratify by")
@click.option("--out-dir", type=click.Path(path_type=Path), default=".", show_default=True, help="Output directory")
@click.option("--force", is_flag=True, help="Overwrite existing output files")
def split_cmd(
    file: Path,
    ratio: float,
    seed: int,
    stratify_by: str,
    out_dir: Path,
    force: bool,
) -> None:
    """Split a dataset into train and eval subsets."""
    dataset = load_benchmark_dataset(file)

    train, eval = split_dataset(dataset, ratio=ratio, seed=seed, stratify_by=stratify_by)

    # Verify
    verify_split(train, eval, dataset)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / f"{dataset.name}_train.json"
    eval_path = out_dir / f"{dataset.name}_eval.json"

    if train_path.exists() and not force:
        raise ClickException(f"Output exists: {train_path}. Use --force to overwrite.")
    if eval_path.exists() and not force:
        raise ClickException(f"Output exists: {eval_path}. Use --force to overwrite.")

    save_benchmark_dataset(train, train_path, force=force)
    save_benchmark_dataset(eval, eval_path, force=force)

    click.echo(f"Train: {train_path} ({len(train.cases)} cases)")
    click.echo(f"Eval:  {eval_path} ({len(eval.cases)} cases)")
    click.echo(f"Train hash: {train.compute_hash()[:16]}")
    click.echo(f"Eval hash:  {eval.compute_hash()[:16]}")


@benchmark_group.command(name="convert")
@click.argument("file", type=click.Path(exists=True, path_type=Path))
@click.option("--out", "out_path", type=click.Path(path_type=Path), required=True, help="Output file path")
@click.option("--force", is_flag=True, help="Overwrite existing output file")
def convert_cmd(file: Path, out_path: Path, force: bool) -> None:
    """Convert a legacy list or synthesize output to benchmark format."""
    dataset = load_benchmark_dataset(file)

    # Check if already in benchmark format
    if _is_benchmark_format_raw(file):
        click.echo(f"Warning: Input is already in benchmark format: {file}")

    if out_path.exists() and not force:
        raise ClickException(f"Output exists: {out_path}. Use --force to overwrite.")

    save_benchmark_dataset(dataset, out_path, force=force)

    click.echo(f"Converted: {file} -> {out_path}")
    click.echo(f"Cases: {len(dataset.cases)}")
    click.echo(f"Hash: {dataset.compute_hash()[:16]}")


def _is_benchmark_format_raw(path: Path) -> bool:
    """Check if file is already in benchmark format without loading fully."""
    import json

    suffix = path.suffix.lower()
    try:
        if suffix in (".yaml", ".yml"):
            import yaml

            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
        else:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    return isinstance(data, dict) and "schema_version" in data and "name" in data and "cases" in data