"""Tests for CLI run-trajectory command."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from rag_score.agentic.types import ToolCall
from rag_score.cli import cli

# YAML configs require PyYAML optional dependency
yaml = pytest.importorskip("yaml", reason="PyYAML optional dependency not installed")


def _fake_agent_runner(query: str) -> tuple[list[ToolCall], str]:
    """Simple agent that returns no tool calls and a fixed answer."""
    return [], "test answer"


def _calculator_agent_runner(query: str) -> tuple[list[ToolCall], str]:
    """Agent that returns a calculator tool call."""
    return (
        [ToolCall(tool_name="calculator", tool_input={"expr": "2+2"}, tool_output="4")],
        "4",
    )


def test_run_trajectory_basic(tmp_path):
    """Test basic run-trajectory command with a simple config."""
    # Create trajectory dataset
    dataset = [
        {"question": "What is 2+2?", "expected_tool_sequence": ["calculator"]},
        {"question": "Search for Python", "expected_tool_sequence": ["search"]},
    ]
    dataset_path = tmp_path / "trajectory_test_set.json"
    dataset_path.write_text(json.dumps(dataset))

    # Create config
    config = {
        "dataset": str(dataset_path),
        "agent": "tests.test_cli_trajectory:_fake_agent_runner",
        "metrics": ["tool_selection_recall", "tool_selection_precision"],
        "max_concurrency": 2,
    }
    config_path = tmp_path / "trajectory_config.yaml"
    import yaml
    config_path.write_text(yaml.dump(config))

    # Run CLI command
    runner = CliRunner()
    result = runner.invoke(cli, ["run-trajectory", str(config_path)])

    # Should succeed
    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert "Running 2 test cases" in result.output
    assert "tool_selection_recall" in result.output or "tool_selection_precision" in result.output


def test_run_trajectory_json_config(tmp_path):
    """Test run-trajectory with JSON config."""
    dataset = [
        {"question": "What is 2+2?", "expected_tool_sequence": ["calculator"]},
    ]
    dataset_path = tmp_path / "trajectory_test_set.json"
    dataset_path.write_text(json.dumps(dataset))

    config = {
        "dataset": str(dataset_path),
        "agent": "tests.test_cli_trajectory:_fake_agent_runner",
        "metrics": ["tool_call_order_correctness"],
    }
    config_path = tmp_path / "trajectory_config.json"
    config_path.write_text(json.dumps(config))

    runner = CliRunner()
    result = runner.invoke(cli, ["run-trajectory", str(config_path)])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    assert "Running 1 test cases" in result.output


def test_run_trajectory_with_custom_agent_factory(tmp_path):
    """Test run-trajectory with custom agent that returns specific tool calls."""
    dataset = [
        {"question": "Calculate 2+2", "expected_tool_sequence": ["calculator"]},
    ]
    dataset_path = tmp_path / "trajectory_test_set.json"
    dataset_path.write_text(json.dumps(dataset))

    config = {
        "dataset": str(dataset_path),
        "agent": "tests.test_cli_trajectory:_calculator_agent_runner",
        "metrics": ["tool_selection_recall", "tool_selection_precision", "tool_call_order_correctness"],
    }
    config_path = tmp_path / "trajectory_config.yaml"
    import yaml
    config_path.write_text(yaml.dump(config))

    runner = CliRunner()
    result = runner.invoke(cli, ["run-trajectory", str(config_path)])

    assert result.exit_code == 0, f"CLI failed: {result.output}"
    # Should show all three metrics
    assert "tool_selection_recall" in result.output
    assert "tool_selection_precision" in result.output
    assert "tool_call_order_correctness" in result.output