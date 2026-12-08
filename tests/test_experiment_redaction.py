"""Tests for secret redaction in experiment tracking."""

from __future__ import annotations

from rag_score.experiments.redaction import redact_error_message, redact_secrets


class TestRedactSecrets:
    """Tests for the redact_secrets function."""

    def test_redact_snake_case_key(self):
        """Keys like api_key should be redacted."""
        result = redact_secrets({"api_key": "sk-1234567890abcdef"})
        assert result == {"api_key": "***REDACTED***"}

    def test_redact_camel_case_key(self):
        """Keys like apiKey should be redacted."""
        result = redact_secrets({"apiKey": "sk-1234567890abcdef"})
        assert result == {"apiKey": "***REDACTED***"}

    def test_redact_kebab_case_key(self):
        """Keys like api-key should be redacted."""
        result = redact_secrets({"api-key": "sk-1234567890abcdef"})
        assert result == {"api-key": "***REDACTED***"}

    def test_redact_dot_case_key(self):
        """Keys like api.key should be redacted."""
        result = redact_secrets({"api.key": "sk-1234567890abcdef"})
        assert result == {"api.key": "***REDACTED***"}

    def test_case_insensitive_redaction(self):
        """Redaction should be case-insensitive."""
        result = redact_secrets({"API_KEY": "sk-123", "ApiKey": "sk-456", "apikey": "sk-789"})
        assert all(v == "***REDACTED***" for v in result.values())

    def test_nested_dict_redaction(self):
        """Secrets in nested dicts should be redacted."""
        result = redact_secrets({
            "judge": {
                "provider": "openai",
                "api_key": "sk-secret123"
            }
        })
        assert result == {
            "judge": {
                "provider": "openai",
                "api_key": "***REDACTED***"
            }
        }

    def test_list_redaction(self):
        """Secrets in lists should be redacted."""
        # Use keys long enough to match the pattern (sk- + 20 chars = 23 total)
        result = redact_secrets({
            "keys": ["sk-11111111111111111111", "sk-22222222222222222222", "normal-value"]
        })
        assert result == {
            "keys": ["***REDACTED***", "***REDACTED***", "normal-value"]
        }

    def test_nested_list_of_dicts(self):
        """Secrets in lists of dicts should be redacted."""
        result = redact_secrets({
            "providers": [
                {"name": "openai", "api_key": "sk-aaa"},
                {"name": "anthropic", "api_key": "sk-ant-bbb"}
            ]
        })
        assert result == {
            "providers": [
                {"name": "openai", "api_key": "***REDACTED***"},
                {"name": "anthropic", "api_key": "***REDACTED***"}
            ]
        }

    def test_allow_list_keys_preserved(self):
        """Keys in the allow-list should NOT be redacted."""
        allowed = [
            "max_tokens", "total_tokens", "tokens_used", "prompt_tokens",
            "completion_tokens", "top_k", "top_p", "temperature",
            "max_retries", "retry_base_delay", "timeout", "chunk_size",
            "chunk_overlap", "questions_per_chunk", "max_concurrency",
            "batch_size", "embedding_dimension", "num_samples", "seed",
            "port", "host", "path", "file", "directory", "url",
            "endpoint", "region", "project", "organization", "model",
            "model_name", "encoder_model", "difficulty_category",
            "dataset_name", "run_id", "project_name", "environment",
            "retriever_config", "generator_config"
        ]
        for key in allowed:
            result = redact_secrets({key: "some-value"})
            assert result == {key: "some-value"}, f"Allow-list key '{key}' was redacted"

    def test_value_pattern_redaction_openai_key(self):
        """OpenAI API key pattern in values should be redacted."""
        result = redact_secrets({"some_key": "sk-1234567890abcdef1234"})
        assert result == {"some_key": "***REDACTED***"}

    def test_value_pattern_redaction_anthropic_key(self):
        """Anthropic API key pattern in values should be redacted."""
        result = redact_secrets({"some_key": "sk-ant-abcdef1234567890"})
        assert result == {"some_key": "***REDACTED***"}

    def test_value_pattern_redaction_github_token(self):
        """GitHub token pattern in values should be redacted."""
        result = redact_secrets({"some_key": "ghp_1234567890abcdef1234567890abcdef1234"})
        assert result == {"some_key": "***REDACTED***"}

    def test_value_pattern_redaction_aws_key(self):
        """AWS access key pattern in values should be redacted."""
        result = redact_secrets({"some_key": "AKIA1234567890ABCDEF"})
        assert result == {"some_key": "***REDACTED***"}

    def test_value_pattern_redaction_bearer_token(self):
        """Bearer token pattern in values should be redacted."""
        result = redact_secrets({"auth": "Bearer sk-1234567890abcdef1234"})
        assert result == {"auth": "Bearer ***REDACTED***"}

    def test_value_pattern_redaction_url_credentials(self):
        """URLs with embedded credentials should be redacted."""
        result = redact_secrets({"url": "https://user:pass@api.example.com"})
        assert result == {"url": "https://***REDACTED***:***REDACTED***@api.example.com"}

    def test_env_var_reference_preserved(self):
        """Environment variable references should be preserved, not resolved."""
        result = redact_secrets({"api_key": "${OPENAI_API_KEY}"})
        assert result == {"api_key": "${OPENAI_API_KEY}"}

    def test_env_var_reference_in_nested(self):
        """Env var references in nested structures should be preserved."""
        result = redact_secrets({
            "judge": {
                "api_key": "${ANTHROPIC_API_KEY}"
            }
        })
        assert result == {
            "judge": {
                "api_key": "${ANTHROPIC_API_KEY}"
            }
        }

    def test_primitive_values_unchanged(self):
        """Non-string primitives should be unchanged."""
        result = redact_secrets({
            "count": 42,
            "ratio": 0.5,
            "enabled": True,
            "null_val": None
        })
        assert result == {
            "count": 42,
            "ratio": 0.5,
            "enabled": True,
            "null_val": None
        }

    def test_empty_dict_and_list(self):
        """Empty structures should be handled."""
        result = redact_secrets({"empty_dict": {}, "empty_list": []})
        assert result == {"empty_dict": {}, "empty_list": []}

    def test_cycle_detection(self):
        """Cycles in data structures should not cause infinite recursion."""
        obj = {"a": 1}
        obj["self"] = obj
        result = redact_secrets(obj)
        assert result["a"] == 1
        assert result["self"] is result  # Cycle preserved as self-reference


class TestRedactErrorMessage:
    """Tests for the redact_error_message function."""

    def test_redact_error_with_secret(self):
        """Error messages containing secrets should be redacted."""
        # Use key long enough to match pattern (sk- + 20 chars)
        error = "Failed to authenticate: Invalid API key sk-1234567890abcdef1234"
        result = redact_error_message(error)
        assert "sk-1234567890abcdef1234" not in result
        assert "***REDACTED***" in result

    def test_truncate_long_error(self):
        """Long error messages should be truncated."""
        error = "x" * 600
        result = redact_error_message(error, max_length=500)
        assert len(result) <= 503  # 500 + "... [truncated]"
        assert result.endswith("... [truncated]")

    def test_short_error_not_truncated(self):
        """Short error messages should not be truncated."""
        error = "Connection timeout"
        result = redact_error_message(error, max_length=500)
        assert result == "Connection timeout"

    def test_error_with_url_credentials(self):
        """Error messages with URL credentials should be redacted."""
        error = "Failed to connect to https://user:pass@api.example.com"
        result = redact_error_message(error)
        assert "user:pass" not in result
        assert "***REDACTED***:***REDACTED***@" in result