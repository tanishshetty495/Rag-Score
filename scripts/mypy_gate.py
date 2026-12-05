#!/usr/bin/env python3
"""
Mypy no-regression gate script.

Runs mypy with all error codes enabled and compares per-file::error_code
counts against a JSON baseline. Fails if any count increases or a new key appears.
"""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

BASELINE_FILE = ".mypy_baseline.json"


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
    Normalizes paths to forward slashes for cross-platform stability.
    """
    counts = Counter()
    # Pattern: file:line: error: message [error-code]
    error_pattern = re.compile(r"^([^\s:]+):\d+:\s+error:.*?\[([a-z-]+)\]$")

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


def load_baseline() -> dict[str, int]:
    """Load baseline from JSON file."""
    path = Path(__file__).parent.parent / BASELINE_FILE
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    # Ensure all keys use forward slashes
    return {k.replace("\\", "/"): v for k, v in data.items()}


def save_baseline(counts: dict[str, int]) -> None:
    """Save baseline to JSON file with sorted keys."""
    path = Path(__file__).parent.parent / BASELINE_FILE
    sorted_counts = dict(sorted(counts.items()))
    with open(path, "w") as f:
        json.dump(sorted_counts, f, indent=2)
        f.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Mypy no-regression gate")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Update baseline with current error counts (never use in CI)",
    )
    args = parser.parse_args()

    print("Running mypy no-regression gate...")

    # Run mypy
    output = run_mypy()

    # Parse current errors
    current_counts = parse_mypy_output(output)

    # Load baseline
    baseline_counts = load_baseline()

    # Compare
    all_keys = set(baseline_counts.keys()) | set(current_counts.keys())

    increased = {}
    decreased = {}
    new_keys = {}

    for key in sorted(all_keys):
        baseline = baseline_counts.get(key, 0)
        current = current_counts.get(key, 0)

        if current > baseline:
            increased[key] = (baseline, current)
        elif current < baseline:
            decreased[key] = (baseline, current)
        elif baseline == 0 and current > 0:
            new_keys[key] = current

    # Print summary
    print(f"Baseline total: {sum(baseline_counts.values())}")
    print(f"Current total:  {sum(current_counts.values())}")
    print(f"Keys in baseline: {len(baseline_counts)}")
    print(f"Keys in current:  {len(current_counts)}")

    if increased:
        print(f"\nINCREASED ERROR COUNTS ({len(increased)}):")
        for key, (baseline, current) in sorted(increased.items()):
            print(f"  {key}: {baseline} -> {current} (+{current - baseline})")

    if new_keys:
        print(f"\nNEW ERROR KEYS ({len(new_keys)}):")
        for key, count in sorted(new_keys.items()):
            print(f"  {key}: {count}")

    if decreased:
        print(f"\nDECREASED ERROR COUNTS ({len(decreased)}):")
        for key, (baseline, current) in sorted(decreased.items()):
            print(f"  {key}: {baseline} -> {current} ({current - baseline})")
        print("\nTo update baseline with these fixes, run:")
        print("  python scripts/mypy_gate.py --update-baseline")

    # Handle --update-baseline
    if args.update_baseline:
        save_baseline(dict(current_counts))
        print("\nBaseline updated.")
        return 0

    # Fail on any increase or new key
    if increased or new_keys:
        print("\nREGRESSION DETECTED: Gate FAILED.")
        return 1

    print("\nNo regression detected. Gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())