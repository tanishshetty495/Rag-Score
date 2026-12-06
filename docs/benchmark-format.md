# Benchmark Dataset Format (Experimental)

> **Experimental**: This format is experimental and may change without notice. Not covered by semantic versioning guarantees.

## Overview

The benchmark dataset format is a versioned, self-describing format for RAG evaluation datasets. It supports:

- **Schema versioning** for forward/backward compatibility
- **Dataset-level metadata** (name, version, description, license, tags)
- **Rich case metadata** with forward-compatible extra fields
- **Content hash** for dataset identity verification
- **Deterministic train/eval splitting** with stratification
- **Multiple input format support** (legacy list, synthesize output, benchmark format)

## Schema

### Dataset Root

```json
{
  "schema_version": 1,
  "name": "my_benchmark",
  "version": "1.0.0",
  "description": "Optional description",
  "created_at": "2026-01-15T10:30:00Z",
  "license": "MIT",
  "tags": ["rag", "qa", "benchmark"],
  "metadata": {},
  "cases": [...]
}
```

| Field | Required | Type | Description |
|-------|----------|------|-------------|
| `schema_version` | Yes | int | Format schema version (current: 1) |
| `name` | Yes | string | Dataset name |
| `version` | No | string | Dataset version (default: "0.0.0") |
| `description` | No | string | Human-readable description |
| `created_at` | No | string (ISO 8601) | Creation timestamp |
| `license` | No | string | License or source attribution |
| `tags` | No | array[string] | Dataset tags |
| `metadata` | No | object | Extra dataset-level fields |
| `cases` | Yes | array[Case] | Test cases |

### Case Object

```json
{
  "id": "case-0001",
  "question": "What is the capital of France?",
  "ground_truth_answer": "Paris",
  "expected_doc_ids": ["doc-france-1", "doc-france-2"],
  "difficulty_category": "easy",
  "metadata": {
    "source": "wikipedia",
    "query_type": "standard"
  }
}
```

| Field | Required | Type | Description |
|-------|----------|------|-------------|
| `id` | Yes | string | Unique case identifier |
| `question` | Yes | string | The question or task |
| `ground_truth_answer` | No | string | Expected answer (alias: `reference`) |
| `expected_doc_ids` | No | array[string] | Expected document IDs for retrieval evaluation |
| `relevant_context` | No | array[string] | Relevant passage texts for generation evaluation (e.g., faithfulness) |
| `difficulty_category` | No | string | Difficulty category |
| `metadata` | No | object | Extra case-level fields |

**Aliases** (accepted on load, serialized as shown):
- `ground_truth_answer` ↔ `reference`

**Note**: `expected_doc_ids` (document IDs) and `relevant_context` (passage texts) are separate fields and are NOT aliases of each other.

**Known difficulty categories** (unknown values allowed but produce warnings):
- `standard`, `adversarial`, `multi_hop`, `unanswerable`
- `easy`, `medium`, `hard`

### Unknown Fields

**Dataset-level**: Any fields not in the root schema are stored in `metadata` and written back on save.

**Case-level**: Any fields not in the case schema are stored in the case's `metadata` and written back on save.

Both are included in the content hash computation.

## Content Hash

The dataset content hash is a SHA-256 of the canonical JSON representation of all cases, sorted by `id`.

**Covered fields** (per case):
- `id`
- `question`
- `ground_truth_answer` (if present)
- `expected_doc_ids` (if present)
- `relevant_context` (if present)
- `difficulty_category` (if present)
- `metadata` (with sorted keys)

**NOT covered** (dataset-level):
- `name`, `version`, `description`, `created_at`, `license`, `tags`, root `metadata`

This ensures the hash represents the *evaluation content* only, not provenance metadata.

The full 64-character hex hash is available via API; the CLI shows a 16-character prefix.

## CLI Commands

All commands are under `rageval benchmark` (Experimental).

### `validate`

```bash
rageval benchmark validate dataset.json
rageval benchmark validate dataset.json --strict
```

Validates a dataset file. Exits 0 on success (no errors), 1 on errors.
With `--strict`, warnings also cause exit 1.

### `info`

```bash
rageval benchmark info dataset.json
```

Shows dataset metadata, case count, difficulty distribution, and content hash.

### `split`

```bash
rageval benchmark split dataset.json --ratio 0.8 --seed 42 --out-dir ./splits
rageval benchmark split dataset.json --ratio 0.7 --seed 123 --stratify-by difficulty_category --out-dir ./splits --force
```

Splits dataset into train/eval with deterministic, stratified splitting.

**Algorithm**:
1. Group cases by `difficulty_category` (None forms its own "unknown" stratum)
2. Within each stratum, sort cases by `sha256(f"{seed}:{id}")`
3. Take first `round(ratio * n)` cases for train, rest for eval
4. Edge cases: stratum of size 1 assigned to train if ratio ≥ 0.5, else eval; ensures at least 1 per split when possible

Options:
- `--ratio`: Train fraction (0 < ratio < 1, default: 0.8)
- `--seed`: Random seed for deterministic split (default: 42)
- `--stratify-by`: Field to stratify by (currently only `difficulty_category`)
- `--out-dir`: Output directory (default: current directory)
- `--force`: Overwrite existing output files

Outputs: `{name}_train.json` and `{name}_eval.json`

### `convert`

```bash
rageval benchmark convert legacy.json --out benchmark.json
rageval benchmark convert legacy.json --out benchmark.json --force
```

Converts legacy list or synthesize output to benchmark format.

- Generates deterministic IDs: `case-0000`, `case-0001`, ...
- Preserves `test_case_id` and `dataset_name` when present
- Defaults: dataset name from filename, version "0.0.0"
- Refuses to overwrite without `--force`
- Warns if input is already in benchmark format

## Loading in Python

```python
from rag_score.core.dataset import load_dataset

# Works with all three formats
test_cases = load_dataset("legacy.json")          # legacy list
test_cases = load_dataset("benchmark.json")       # benchmark format
test_cases = load_dataset("synthesized.json")     # synthesize output
```

All three formats return `list[TestCase]` with identical field mapping.

## Example

See `examples/benchmark_example.json` for a minimal valid example.

## Changelog

- v0.13.0 (Unreleased): Initial experimental release