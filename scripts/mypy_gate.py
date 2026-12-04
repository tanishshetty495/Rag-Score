#!/usr/bin/env python3
"""
Mypy no-regression gate script.

Runs mypy and compares output against a baseline file.
Fails if new errors are introduced.
"""

import subprocess
import sys
import os

BASELINE_FILE = ".mypy_baseline.txt"


def run_mypy() -> tuple[int, str]:
    """Run mypy and return exit code and output."""
    result = subprocess.run(
        ["mypy", "--config-file", "pyproject.toml", "rag_score/"],
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stdout + result.stderr


def load_baseline() -> set[str]:
    """Load baseline errors from file."""
    if not os.path.exists(BASELINE_FILE):
        return set()
    with open(BASELINE_FILE) as f:
        return set(line.strip() for line in f if line.strip())


def extract_errors(output: str) -> set[str]:
    """Extract error lines from mypy output."""
    errors = set()
    for line in output.splitlines():
        if ": error:" in line:
            # Normalize the error line (remove column numbers which may vary)
            # Format: file:line: error: message [code]
            parts = line.split(": error: ", 1)
            if len(parts) == 2:
                file_line = parts[0]
                message = parts[1]
                # Keep file:line: error: message [code]
                errors.add(f"{file_line}: error: {message}")
    return errors


def main() -> int:
    print("Running mypy no-regression gate...")

    # Run mypy
    exit_code, output = run_mypy()

    # Extract current errors
    current_errors = extract_errors(output)

    # Load baseline
    baseline_errors = load_baseline()

    # Find new errors
    new_errors = current_errors - baseline_errors

    # Find fixed errors (for info)
    fixed_errors = baseline_errors - current_errors

    print(f"Baseline errors: {len(baseline_errors)}")
    print(f"Current errors:  {len(current_errors)}")
    print(f"New errors:      {len(new_errors)}")
    print(f"Fixed errors:    {len(fixed_errors)}")

    if new_errors:
        print("\nNEW ERRORS (regression detected):")
        for err in sorted(new_errors):
            print(f"  {err}")
        return 1

    if fixed_errors:
        print("\nFIXED ERRORS (improvements):")
        for err in sorted(fixed_errors):
            print(f"  {err}")

    print("\nNo regression detected. Gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())