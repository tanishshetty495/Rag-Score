"""Benchmark dataset splitting utilities.

Experimental: API may change without notice.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from rag_score.datasets.models import BenchmarkCase, BenchmarkDataset


def _case_sort_key(case: BenchmarkCase, seed: int) -> str:
    """Generate a deterministic sort key for a case within a stratum.

    Uses SHA-256 of f"{seed}:{id}" for deterministic, seed-dependent ordering.
    """
    return hashlib.sha256(f"{seed}:{case.id}".encode()).hexdigest()


def split_dataset(
    dataset: BenchmarkDataset,
    *,
    ratio: float = 0.8,
    seed: int = 42,
    stratify_by: str = "difficulty_category",
) -> tuple[BenchmarkDataset, BenchmarkDataset]:
    """Split a dataset into train and eval subsets deterministically.

    Args:
        dataset: The dataset to split
        ratio: Fraction for train set (0 < ratio < 1)
        seed: Random seed for deterministic splitting
        stratify_by: Field to stratify by (currently only "difficulty_category" supported)

    Returns:
        Tuple of (train_dataset, eval_dataset) as new BenchmarkDataset objects

    Raises:
        ValueError: If ratio is not in (0, 1), or stratify_by is unsupported
    """
    if not 0 < ratio < 1:
        raise ValueError(f"ratio must be in (0, 1), got {ratio}")

    if stratify_by != "difficulty_category":
        raise ValueError(f"Unsupported stratify_by: {stratify_by}. Only 'difficulty_category' is supported.")

    # Require at least 2 cases total to split meaningfully
    if len(dataset.cases) < 2:
        raise ValueError(
            f"Cannot split dataset with fewer than 2 cases (got {len(dataset.cases)}). "
            f"Need at least 2 cases to create both train and eval splits."
        )

    # Group cases by stratum
    strata: dict[str, list[BenchmarkCase]] = defaultdict(list)
    for case in dataset.cases:
        key = getattr(case, stratify_by) or "unknown"
        strata[key].append(case)

    # Sort cases within each stratum deterministically
    stratum_sorted_cases: dict[str, list[BenchmarkCase]] = {}
    for stratum_name, cases in strata.items():
        stratum_sorted_cases[stratum_name] = sorted(cases, key=lambda c: _case_sort_key(c, seed))

    # Compute train_count for each stratum using round(ratio * n)
    stratum_train_counts: dict[str, int] = {}
    for stratum_name, sorted_cases in stratum_sorted_cases.items():
        n = len(sorted_cases)
        train_count = round(ratio * n)

        # Ensure at least 1 in each split per stratum if possible (for n > 1)
        if train_count == n and n > 1:
            train_count = n - 1

        stratum_train_counts[stratum_name] = train_count

    # Build train and eval lists
    train_cases: list[BenchmarkCase] = []
    eval_cases: list[BenchmarkCase] = []
    for stratum_name, sorted_cases in stratum_sorted_cases.items():
        train_count = stratum_train_counts[stratum_name]
        train_cases.extend(sorted_cases[:train_count])
        eval_cases.extend(sorted_cases[train_count:])

    # Edge case: if one split is empty, adjust the largest stratum
    # to give at least 1 case to the empty split
    if (not train_cases or not eval_cases) and strata:
            # Use deterministic ordering: max by (size, -name) so ties pick alphabetically first
            # This ensures we adjust from the stratum that comes first alphabetically
            largest_stratum_name = max(
                strata.keys(),
                key=lambda k: (len(strata[k]), -ord(k[0]) if k else 0)  # tie-break by name for determinism
            )
            # Actually simpler: just use min for tie-breaking to get alphabetically first
            max_size = max(len(v) for v in strata.values())
            largest_candidates = [k for k, v in strata.items() if len(v) == max_size]
            largest_stratum_name = min(largest_candidates)  # alphabetically first

            sorted_cases = stratum_sorted_cases[largest_stratum_name]
            train_count = stratum_train_counts[largest_stratum_name]

            if not train_cases and eval_cases:
                # Move first case from eval to train
                moved = sorted_cases[train_count]
                eval_cases.remove(moved)
                train_cases.insert(0, moved)
                stratum_train_counts[largest_stratum_name] += 1
            elif not eval_cases and train_cases:
                # Move last case from train to eval
                moved = sorted_cases[train_count - 1]
                train_cases.remove(moved)
                eval_cases.append(moved)
                stratum_train_counts[largest_stratum_name] -= 1

    # Create new datasets preserving metadata
    train_dataset = BenchmarkDataset(
        schema_version=dataset.schema_version,
        name=f"{dataset.name}_train",
        version=dataset.version,
        description=dataset.description,
        created_at=dataset.created_at,
        license=dataset.license,
        tags=dataset.tags,
        metadata=dict(dataset.metadata),
        cases=train_cases,
    )

    eval_dataset = BenchmarkDataset(
        schema_version=dataset.schema_version,
        name=f"{dataset.name}_eval",
        version=dataset.version,
        description=dataset.description,
        created_at=dataset.created_at,
        license=dataset.license,
        tags=dataset.tags,
        metadata=dict(dataset.metadata),
        cases=eval_cases,
    )

    return train_dataset, eval_dataset


def verify_split(train: BenchmarkDataset, eval: BenchmarkDataset, original: BenchmarkDataset) -> None:
    """Verify that a split is valid (no overlap, all cases preserved).

    Raises:
        ValueError: If split is invalid
    """
    train_ids = {c.id for c in train.cases}
    eval_ids = {c.id for c in eval.cases}
    original_ids = {c.id for c in original.cases}

    # No overlap
    overlap = train_ids & eval_ids
    if overlap:
        raise ValueError(f"Split overlap: cases in both train and eval: {overlap}")

    # All cases preserved
    combined = train_ids | eval_ids
    if combined != original_ids:
        missing = original_ids - combined
        extra = combined - original_ids
        msg = []
        if missing:
            msg.append(f"missing cases: {missing}")
        if extra:
            msg.append(f"extra cases: {extra}")
        raise ValueError("Split does not preserve all cases: " + "; ".join(msg))

    # Counts add up
    if len(train.cases) + len(eval.cases) != len(original.cases):
        raise ValueError("Split case counts don't match original")