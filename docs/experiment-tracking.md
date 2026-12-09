# Experiment Run Tracking (Experimental)

> **Experimental**: This API is new and may change without notice.

Experiment run tracking records what was run, with what configuration, and what came out — for reproducibility, auditing, and later comparison. It is **opt-in** and does not change the default behavior of `rageval run`.

## Quick Start

Add an `experiment` section to your run config:

```yaml
dataset: test_set.json
retriever: my_module:my_retriever
generator: my_module:my_generator
metrics: [precision_at_5, recall_at_5, mrr, ndcg_at_5]

experiment:
  track: true
  project_name: "my-rag-project"
  notes: "Baseline run with new retriever"
  tags: ["baseline", "v1"]
```

Run as usual:

```bash
rageval run config.yaml
```

The run will be recorded under `.rageval/runs/<run_id>/` with:
- `run.json` — the full `RunRecord`
- `results.json` — copy of the original result JSON (for `rageval compare` / `rageval gate`)

## What Is Recorded

| Field | Description |
|-------|-------------|
| `schema_version` | Record schema version (current: 1) |
| `run_id` | Unique, sortable ID (UTC timestamp + random suffix, e.g. `20261207-143022-a1b2`) |
| `project_name` | Project for grouping runs |
| `created_at` | Run start time (UTC) |
| `status` | `completed` or `failed` |
| `duration_seconds` | Total run duration |
| `environment` | rag-score version, Python version, platform, git commit (if available) |
| `dataset` | Name, version, case count, content hash (SHA-256), path (filename only) |
| `config_snapshot` | Full run config with **secrets redacted** |
| `metrics` | Metric names and parameters used |
| `judge_info` | Provider and model name only (no base_url, no credentials) |
| `seed` | Random seed if set |
| `aggregates` | Per-metric: mean, scored_count, error_count |
| `performance` | Latency mean/p50/p95 (ms), total tokens, total cost (USD), retries |
| `notes` | User-provided notes |
| `tags` | User-provided tags |

## Secret Redaction

The config snapshot is **automatically redacted** before storage. Redaction applies to:

### Key-based redaction
Keys matching sensitive patterns (case-insensitive, whole-word after splitting on `_`, `-`, `.`, and camelCase boundaries):
- `api_key`, `access_token`, `password`, `secret`, `authorization`, `credential`
- `apiKey`, `accessToken`, `apiSecret`, `clientSecret`, etc.

**Allow-list** (never redacted even if they match): `max_tokens`, `total_tokens`, `tokens_used`, `prompt_tokens`, `completion_tokens`, `top_k`, `top_p`, `temperature`, `max_retries`, `retry_base_delay`, `timeout`, `chunk_size`, `chunk_overlap`, `questions_per_chunk`, `max_concurrency`, `batch_size`, `embedding_dimension`, `num_samples`, `seed`, `port`, `host`, `path`, `file`, `directory`, `url`, `endpoint`, `region`, `project`, `organization`, `model`, `model_name`, `encoder_model`, `difficulty_category`, `dataset_name`, `run_id`, `project_name`, `environment`, `retriever_config`, `generator_config`.

### Value-pattern redaction
Values matching known secret formats, **regardless of key**:
- OpenAI keys: `sk-...`
- Anthropic keys: `sk-ant-...`
- GitHub tokens: `ghp_...`, `gho_...`, `ghu_...`, `ghs_...`, `ghr_...`
- AWS keys: `AKIA...`, 40-char secrets
- Bearer tokens: `Bearer <token>`
- URLs with credentials: `https://user:pass@host` → `https://***REDACTED***:***REDACTED***@host`

### Environment variables
Config values that are env-var references (e.g., `${OPENAI_API_KEY}`) are stored as-is — **the resolved value is never recorded**.

### Error messages
Error messages in failed runs are redacted (same value patterns) and truncated to 500 characters.

## Privacy

- **Dataset path**: Stored as filename only (no full path, no hostname)
- **Environment**: No hostname, no username
- **Judge info**: Provider + model name only; `base_url` omitted; credentials redacted if present
- **Environment info**: Typed model (`EnvironmentInfo`), not a raw dict

## Run ID Format

- Default: `YYYYMMDD-HHMMSS-xxxx` (UTC timestamp + 4 hex chars)
- User-provided IDs validated:
  - No path separators (`/`, `\`)
  - No `..`
  - No Windows reserved names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`, `LPT1`–`LPT9`)
  - No colons (`:`)
  - Max 100 characters
  - Safe chars only: alphanumerics, underscore, hyphen, dot

## Storage

- Location: `.rageval/runs/<run_id>/` (relative to current directory)
- Configurable via `experiment.dir` in config or `--dir` flag in `runs` commands
- Atomic writes: temp directory → rename
- Exclusive directory creation: `mkdir` without `exist_ok` prevents overwrites
- No partial directories left on failure
- Deterministic JSON: sorted keys, explicit `null` (no `exclude_none`)
- `.rageval/` added to `.gitignore`

## Opt-in Only

**Default behavior is unchanged.** Without `experiment.track: true`, `rageval run` produces exactly the same output as before.

## Failed Runs

- If the run fails (exception, Ctrl+C), a record is still written with `status: "failed"` and the redacted error message
- Ctrl+C records `error: "interrupted"`
- Experiment tracking errors **never break the run** — they emit a warning and continue

## Dataset Information

| Source | Name | Version | Hash | Inferred |
|--------|------|---------|------|----------|
| Benchmark format | `BenchmarkDataset.name` | `BenchmarkDataset.version` | `BenchmarkDataset.compute_hash()` | `false` |
| Legacy list | filename (stem) | `"0.0.0"` | Canonical hash via same path as benchmark | `true` |
| Synthesize output | `dataset_name` from first case or filename | `"0.0.0"` | Canonical hash | `true` |

## Performance Math

- **Errored cases**: Excluded from metric means, counted in `error_count`
- **Latency**: `retrieval_latency_ms + generation_latency_ms` from each successful `EvalResult`
- **Percentiles**: Nearest-rank method (p50 = median, p95 = 95th percentile)
- **Empty inputs**: `null` (not 0)
- **Tokens/Cost**: `null` when telemetry disabled; when enabled, marked as `estimated: true`

## Python API

```python
from rag_score.experiments import ExperimentStore, RunRecord, build_run_record

# Create store (uses .rageval/runs by default)
store = ExperimentStore()
store = ExperimentStore(path="/custom/path")

# Build a RunRecord from run components
record = build_run_record(
    report=report,
    run_config=run_config,
    test_cases=test_cases,
    dataset=dataset,
    dataset_path="test_set.json",
    metrics=metrics,
    judge=judge,
    raw_config=config_dict,
    start_time=start_time,
    end_time=end_time,
    status="completed",
    notes="My notes",
    tags=["baseline"],
)

# Save
store.save(record, results_json)  # results_json optional, for compare/gate compat

# Load
loaded = store.load(run_id)

# List
all_runs = store.list(project_name="my-project", limit=10)
```

## CLI Commands

### `rageval runs list`

List tracked runs, newest first.

```bash
rageval runs list
rageval runs list --project my-project --limit 5 --json
rageval runs list --dir /custom/path
```

Options:
- `--project`, `-p`: Filter by project name
- `--limit`, `-l`: Maximum runs to show
- `--dir`: Experiment store directory
- `--json`: Output as JSON

### `rageval runs show`

Show full details of a run.

```bash
rageval runs show 20261207-143022-a1b2
rageval runs show 20261207-143022-a1b2 --json
rageval runs show 20261207-143022-a1b2 --dir /custom/path
```

Options:
- `--dir`: Experiment store directory
- `--json`: Output full record as JSON

Exit codes:
- `0`: Success
- `1`: Run not found or corrupt

## Compatibility

- The original result JSON is copied into each run directory as `results.json`
- `rageval compare results_a.json results_b.json` works unchanged
- `rageval gate results.json --baseline baseline.json` works unchanged
- No changes to `rageval run` output or behavior when `experiment.track` is not set

## Sample `run.json`

```json
{
  "schema_version": 1,
  "run_id": "20261207-143022-a1b2",
  "project_name": "my-rag-project",
  "created_at": "2026-12-07T14:30:22.123456+00:00",
  "status": "completed",
  "duration_seconds": 45.2,
  "environment": {
    "rag_score_version": "0.13.0",
    "python_version": "3.11.9",
    "platform": "Linux-5.15.0-x86_64-with-glibc2.35",
    "git_commit": "abc123def456"
  },
  "dataset": {
    "name": "hotpotqa",
    "version": "1.0.0",
    "case_count": 100,
    "content_hash": "a1b2c3d4e5f6...",
    "path": "hotpotqa.json",
    "inferred": false
  },
  "config_snapshot": {
    "dataset": "hotpotqa.json",
    "retriever": "my_module:my_retriever",
    "generator": "my_module:my_generator",
    "metrics": ["precision_at_5", "recall_at_5"],
    "telemetry": {
      "model_name": "gpt-4o-mini",
      "pricing": {
        "gpt-4o-mini": [0.00015, 0.0006]
      }
    },
    "judge": {
      "provider": "openai",
      "model": "gpt-4o-mini",
      "api_key": "***REDACTED***"
    }
  },
  "metrics": [
    {"name": "precision_at_5", "parameters": {"k": 5}},
    {"name": "recall_at_5", "parameters": {"k": 5}}
  ],
  "judge_info": {
    "provider": "openai",
    "model": "gpt-4o-mini"
  },
  "aggregates": {
    "precision_at_5": {"mean": 0.72, "scored_count": 98, "error_count": 2},
    "recall_at_5": {"mean": 0.68, "scored_count": 98, "error_count": 2}
  },
  "performance": {
    "latency_mean_ms": 1250.5,
    "latency_p50_ms": 1100.0,
    "latency_p95_ms": 2100.0,
    "total_tokens": 150000,
    "total_tokens_estimated": true,
    "total_cost_usd": 0.135,
    "total_cost_estimated": true,
    "total_retries": 3
  },
  "notes": "Baseline run with new retriever",
  "tags": ["baseline", "v1"]
}
```

> The sample above shows redacted secrets (`***REDACTED***`) and no real-looking credentials.

## What Is NOT Included

This feature is **run tracking only**. It does NOT include:
- Run comparison or `benchmark run` command
- Agent evaluation or failure analysis
- Optimization or dashboard
- SQLite append for run records (run records use plain JSON files; the existing star-schema export is for per-run evaluation data, not run metadata)
- Delete command for runs