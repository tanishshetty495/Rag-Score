# Comparing Runs (Experimental)

> **Experimental**: This feature is experimental and the API/CLI may change without notice.

The `rageval runs compare` command compares two tracked experiment runs from the experiment store, providing statistical analysis of metric differences.

## Quick Start

```bash
# List available runs
rageval runs list

# Compare two runs (baseline vs candidate)
rageval runs compare 20260101-120000-a1b2 20260102-120000-c3d4

# With constraints for CI/CD
rageval runs compare run_a run_b \
  --max-regression faithfulness=-0.02 \
  --min-improvement precision_at_5=0.02 \
  --require-significance
```

## What Gets Compared

### Quality Metrics (Paired Analysis)

When per-case scores are available in both runs (stored as `per_case_scores.json`), the comparison performs **paired analysis** by matching cases on `case_id`:

| Statistic | Description |
|-----------|-------------|
| **Mean A / Mean B** | Average score for each run |
| **Δ (Delta)** | Absolute difference: `Mean B - Mean A` |
| **Rel Δ** | Relative difference: `Δ / Mean A` (null if Mean A = 0) |
| **n_paired** | Number of cases with scores in both runs |
| **CI (95%)** | Percentile bootstrap CI for mean paired difference (10,000 resamples, deterministic seed) |
| **d (Cohen's d_z)** | Effect size: `mean(diff) / sample_std(diff)` with ddof=1; null if n<2 or zero variance |
| **p_adj** | Holm-Bonferroni adjusted p-value from paired permutation test |
| **Improved / Unchanged / Worsened** | Count of cases where B > A, B = A, B < A |

### Paired Permutation Test

- **Exact** for n ≤ 20: enumerates all 2ⁿ sign flips
- **Monte Carlo** for n > 20: 10,000 resamples with +1 correction (p never 0)
- Two-sided test on the sum of paired differences
- Uses `random.Random(seed)` for reproducibility (default seed=42)

### Holm-Bonferroni Correction

- Family = quality metrics being compared (excludes latency/cost)
- Step-down procedure with monotonicity enforcement
- Adjusted p-values capped at 1.0
- Filtering with `--metric` changes the family

### Unpaired Fallback

When per-case scores are unavailable (missing files or empty) or cases cannot be paired:
- Uses aggregate means only
- Labeled as `unpaired` in output
- If both runs have per-case scores but **no case IDs match**, Welch's t-test is attempted on all unpaired scores (requires SciPy)
- If datasets differ (with `--allow-different-datasets`), Welch's t-test is used on matched cases' scores (requires SciPy)
- If Welch's t-test is unavailable (SciPy not installed), no p-value is produced and a note explains the limitation

### Performance Metrics

Shown alongside quality metrics (no statistical tests):
- Latency: mean, p50, p95 (ms)
- Total tokens
- Total cost (USD)
- Missing values shown as `N/A` (never zero)

## Compatibility Checks

Before comparing, the following are checked:

| Check | Mismatch Action |
|-------|-----------------|
| Dataset content hash | **Error** (use `--allow-different-datasets` to proceed) |
| Case count | Warning |
| Metric names/parameters | Warning (metrics in only one run listed) |
| rag-score version | Warning |
| Judge provider/model | Warning |

## Constraints (CI/CD Gates)

Exit codes:
- **0**: All constraints met
- **1**: Constraint violated
- **2**: Invalid input or incompatible runs

### `--max-regression metric=threshold`

- `threshold` ≤ 0 (e.g., `-0.02`)
- Regression = `B - A` (negative means B is worse)
- Passes if `delta ≥ threshold` (boundary inclusive)
- Example: `--max-regression faithfulness=-0.02` means faithfulness can drop at most 0.02

### `--min-improvement metric=threshold`

- `threshold` > 0 (e.g., `0.02`)
- Passes if `delta ≥ threshold`

### `--require-significance`

- Only counts as violation if **Holm-adjusted p < alpha** (default 0.05)
- If no p-value available (unpaired), violation is reported but flagged as "no significance test"

## Minimum Sample Size

A heuristic minimum of **20 paired cases** is recommended for reliable statistics.
Below this, results are reported with a warning labeled as a heuristic.

## Output Formats

### Table (Default)

Markdown table with paired/unpaired markers and constraint violations flagged with ⚠️.

### JSON (`--json`)

Structured output with schema version (deterministic - no timestamp):

```json
{
  "schema_version": 1,
  "run_a": "20260101-120000-a1b2",
  "run_b": "20260102-120000-c3d4",
  "compatible": true,
  "compatibility_warnings": [...],
  "compatibility_errors": [],
  "metrics": [
    {
      "metric_name": "faithfulness",
      "mean_a": 0.85,
      "mean_b": 0.87,
      "delta": 0.02,
      "rel_delta": 0.0235,
      "scored_a": 100,
      "scored_b": 100,
      "errors_a": 0,
      "errors_b": 0,
      "paired": true,
      "n_paired": 100,
      "ci_lower": 0.005,
      "ci_upper": 0.035,
      "cohens_d": 0.45,
      "p_value": 0.012,
      "p_adjusted": 0.024,
      "p_method": "permutation_exact",
      "n_improved": 58,
      "n_unchanged": 12,
      "n_worsened": 30
    }
  ],
  "performance": [...],
  "constraints_passed": true,
  "constraint_violations": []
}
```

- Deterministic key order (same fields, same order every run)
- No timestamp field (ensures identical output for same inputs + seed)
- No NaN/Infinity (uses `null`)
- Unavailable statistics (CI, effect size, p-value) are `null`
- Strict JSON parseable with `parse_constant` rejecting NaN/Infinity
- Includes method names for reproducibility

### JSON Error Response (`--json` with invalid input)

When `--json` is specified and an error occurs (e.g., corrupt per_case_scores.json, incompatible runs), the output is a JSON error object instead of the full comparison schema:

```json
{
  "schema_version": 1,
  "error": "comparison_error",
  "message": "Malformed per_case_scores.json for run 'run-a': Expecting value: line 1 column 1 (char 0)"
}
```

- Exit code remains 2 for errors
- `schema_version` matches the success schema version
- `error` is a machine-readable identifier (`comparison_error`)
- `message` contains a human-readable diagnostic
- No traceback, ANSI escape sequences, or plain-text prefixes in stdout
- Table mode (default) retains readable diagnostic text

## Python API

```python
from rag_score.experiments import ExperimentStore, compare_runs

store = ExperimentStore()  # or ExperimentStore(base_path="custom/path")
result = compare_runs(
    run_a_id="20260101-120000-a1b2",
    run_b_id="20260102-120000-c3d4",
    store=store,
    confidence=0.95,
    seed=42,
    max_regression={"faithfulness": -0.02},
    min_improvement={"precision_at_5": 0.02},
    require_significance=True,
    alpha=0.05,
)

# Access results
for m in result.metrics:
    print(f"{m.metric_name}: Δ={m.delta:.3f}, p_adj={m.p_adjusted}")

# JSON output
import json
print(json.dumps(result.to_json_dict(), indent=2))
```

## Read-Only Guarantee

The comparison **never modifies** run directories or result files. A test verifies that directory contents and mtimes are unchanged after comparison.

## What's NOT Included

- No automatic "better/worse" verdict across quality, latency, and cost
- No dashboard or visualization
- No automated acceptance of candidates
- No benchmark run execution (use `rageval run` for that)
- No failure analysis or root cause detection
- The existing `rageval compare` and `rageval gate` commands are unchanged