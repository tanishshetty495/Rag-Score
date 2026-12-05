#!/usr/bin/env python3
"""Generate mypy baseline as JSON mapping file::error_code -> count.

Paths are normalized to forward slashes for cross-platform stability.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


def run_mypy() -> str:
    """Run mypy and return stdout."""
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", "pyproject.toml", "rag_score"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent,
    )
    return result.stdout


def parse_mypy_output(output: str) -> Counter:
    """Parse mypy output into Counter of file::error_code -> count.

    Ignores note lines and summary lines.
    Normalizes paths to forward slashes.
    """
    counts = Counter()
    # Pattern: file:line: error: message [error-code]
    # Note lines start with whitespace + "note:" or are continuation lines
    error_pattern = re.compile(
        r"^([^\s:]+):\d+:\s+error:.*?\[([a-z-]+)\]$"
    )

    for line in output.splitlines():
        line = line.rstrip()
        # Skip note lines (indented) and summary lines
        if line.startswith(" ") or line.startswith("\t"):
            continue
        if line.startswith("Found ") or line.startswith("Error:"):
            continue

        match = error_pattern.match(line)
        if match:
            file_path = match.group(1).replace("\\", "/")
            error_code = match.group(2)
            key = f"{file_path}::{error_code}"
            counts[key] += 1

    return counts


def main():
    output = run_mypy()
    counts = parse_mypy_output(output)

    # Sort keys for stable diffs
    sorted_counts = dict(sorted(counts.items()))

    baseline_path = Path(__file__).parent.parent / ".mypy_baseline.json"
    with open(baseline_path, "w") as f:
        json.dump(sorted_counts, f, indent=2)
        f.write("\n")

    total = sum(sorted_counts.values())
    print(f"Generated baseline: {baseline_path}")
    print(f"Total errors: {total}")
    print(f"Unique file::error_code keys: {len(sorted_counts)}")

    # Print summary by error code
    by_code = Counter()
    for key, count in sorted_counts.items():
        code = key.split("::")[-1]
        by_code[code] += count

    print("\nBy error code:")
    for code, count in sorted(by_code.items(), key=lambda x: -x[1]):
        print(f"  {code}: {count}")


if __name__ == "__main__":
    main()