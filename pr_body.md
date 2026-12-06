## Summary

This PR cleans up the repository by:
1. Adding a **Type checking** section to CONTRIBUTING.md
2. Removing clearly junk and unreferenced files
3. Updating .gitignore with missing patterns

## Changes

### Docs
- **CONTRIBUTING.md**: Added "Type checking" section documenting the mypy no-regression gate, rules for contributors, and history note (baseline went from 74 to 68 after fixing 8 errors and exposing 2 more).

### Removed (junk & unreferenced)
- `.github/workflows/ragmark-eval-template.yml.backup` - backup workflow file
- `eval_config.yaml.bak` - backup config file
- `server.log` - log file
- `PR_DESCRIPTION.md` - PR description draft
- `PR_DESCRIPTION_5c.md` - PR description draft
- `PR_DESCRIPTION_telemetry.md` - PR description draft

### Updated
- **.gitignore**: Added missing patterns: `*.log`, `*.bak`, `*.backup`, `.venv*/`, `CDfinal/`, `projectsrag-score-repodocs/`

### Kept (pending decision / referenced)
The following files were NOT removed as they are either referenced in tests/code or their purpose is unclear:
- `a.json`, `b.json` - referenced in CHANGELOG.md and tests/test_cli.py (test fixtures)
- `query_cache.py` - no references found
- `demo_config.yaml`, `demo_docs/test.txt`, `demo_pipeline.py`, `demo_server.py`, `demo_test_set.json` - demo files (demo_pipeline.py and demo_server.py referenced in tests/config)
- `IMPLEMENTATION_COMPLETE.md` - implementation notes
- `test_docs/doc1.txt` - test document
- `test_smoke/config.json`, `test_smoke/fake_generator.py`, `test_smoke/fake_pipeline.py`, `test_smoke/fake_retriever.py` - smoke test fixtures

## Verification
- ✅ All 640 tests pass
- ✅ ruff check passes
- ✅ mypy gate passes (baseline: 68 errors, 27 keys)

No secrets, keys, or personal data found in removed files.