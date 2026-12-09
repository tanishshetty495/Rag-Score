"""Secret redaction utilities for experiment tracking.

This module provides functions to redact sensitive information from
configuration dictionaries before storing them in experiment records.

Redaction rules:
1. Key-based redaction: keys matching sensitive patterns (case-insensitive,
   whole-word after splitting on _, -, ., and camelCase boundaries)
2. Value-based redaction: values matching known secret patterns
3. Allow-list: certain keys are never redacted even if they match patterns
4. Env var references (${VAR}) are preserved as-is (never resolved)
"""

from __future__ import annotations

import re
from typing import Any

# Keys that are NEVER redacted even if they match sensitive patterns
# These are known-safe configuration parameters
REDACTION_ALLOW_LIST: frozenset[str] = frozenset({
    "max_tokens",
    "total_tokens",
    "tokens_used",
    "prompt_tokens",
    "completion_tokens",
    "top_k",
    "top_p",
    "temperature",
    "max_retries",
    "retry_base_delay",
    "timeout",
    "chunk_size",
    "chunk_overlap",
    "questions_per_chunk",
    "max_concurrency",
    "batch_size",
    "embedding_dimension",
    "num_samples",
    "seed",
    "port",
    "host",
    "path",
    "file",
    "directory",
    "url",
    "endpoint",
    "region",
    "project",
    "organization",
    "model",
    "model_name",
    "encoder_model",
    "difficulty_category",
    "dataset_name",
    "run_id",
    "project_name",
    "environment",
    "retriever_config",
    "generator_config",
})

# Compiled regex patterns for value-based redaction
# These match common secret formats regardless of the key they appear under
VALUE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # OpenAI API keys
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "***REDACTED***"),
    # Anthropic API keys
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"), "***REDACTED***"),
    # GitHub personal access tokens
    (re.compile(r"\bghp_[A-Za-z0-9]{36}\b"), "***REDACTED***"),
    # GitHub OAuth tokens
    (re.compile(r"\bgho_[A-Za-z0-9]{36}\b"), "***REDACTED***"),
    # GitHub user-to-server tokens
    (re.compile(r"\bghu_[A-Za-z0-9]{36}\b"), "***REDACTED***"),
    # GitHub server-to-server tokens
    (re.compile(r"\bghs_[A-Za-z0-9]{36}\b"), "***REDACTED***"),
    # GitHub refresh tokens
    (re.compile(r"\bghr_[A-Za-z0-9]{36}\b"), "***REDACTED***"),
    # AWS access key IDs
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "***REDACTED***"),
    # AWS secret access keys
    (re.compile(r"\b[0-9a-zA-Z/+]{40}\b"), "***REDACTED***"),
    # Bearer tokens in Authorization headers
    (re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}\b", re.IGNORECASE), "Bearer ***REDACTED***"),
    # Generic API key patterns (key=value or "key": "value")
    (re.compile(r'(?i)(?:api[_-]?key|access[_-]?token|secret[_-]?key)\s*[:=]\s*["\']?[A-Za-z0-9._-]{20,}["\']?'), "***REDACTED***"),
    # URLs with embedded credentials (user:pass@host)
    (re.compile(r"\b(\w+://)([^:]+):([^@]+)@"), r"\1***REDACTED***:***REDACTED***@"),
]

# Pattern to detect env var references like ${VAR_NAME} or $VAR_NAME
ENV_VAR_PATTERN = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$|^\$[A-Za-z_][A-Za-z0-9_]*$")

# Key patterns that trigger redaction (case-insensitive, whole word)
# Split on _, -, ., and camelCase boundaries
SENSITIVE_KEY_PATTERNS: list[str] = [
    "api_key",
    "apikey",
    "access_token",
    "accesstoken",
    "secret_key",
    "secretkey",
    "password",
    "passwd",
    "pwd",
    "authorization",
    "auth_token",
    "authtoken",
    "credential",
    "credentials",
    "private_key",
    "privatekey",
    "api_secret",
    "apisecret",
    "client_secret",
    "clientsecret",
    "refresh_token",
    "refreshtoken",
    "bearer_token",
    "bearertoken",
    "session_id",
    "sessionid",
    "auth_key",
    "authkey",
    "secret",
    "token",
    "key",  # generic, but allow-listed keys override
]


def _split_words(key: str) -> list[str]:
    """Split a key into words on _, -, ., and camelCase boundaries."""
    # Replace separators with spaces
    key = key.replace("_", " ").replace("-", " ").replace(".", " ")
    # Split camelCase
    key = re.sub(r"([a-z])([A-Z])", r"\1 \2", key)
    return [w.lower() for w in key.split() if w]


def _is_sensitive_key(key: str) -> bool:
    """Check if a key matches any sensitive pattern (whole word, case-insensitive)."""
    if key in REDACTION_ALLOW_LIST:
        return False

    words = _split_words(key)

    for pattern in SENSITIVE_KEY_PATTERNS:
        pattern_words = _split_words(pattern)
        # Check if pattern words appear as a contiguous subsequence
        for i in range(len(words) - len(pattern_words) + 1):
            if words[i:i + len(pattern_words)] == pattern_words:
                return True

    return False


def _redact_value(value: str) -> str:
    """Redact known secret patterns from a string value."""
    result = value
    for pattern, replacement in VALUE_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def _is_env_var_reference(value: str) -> bool:
    """Check if a string is an env var reference like ${VAR} or $VAR."""
    return bool(ENV_VAR_PATTERN.match(value))


def redact_secrets(obj: Any, *, _seen: dict[int, Any] | None = None) -> Any:
    """Recursively redact secrets from a configuration object.

    Args:
        obj: The object to redact (dict, list, or primitive)
        _seen: Internal dict to track visited objects (handles cycles, preserves identity)

    Returns:
        A new object with secrets redacted. Original is not modified.
        For cyclic structures, the same object identity is preserved.
    """
    if _seen is None:
        _seen = {}

    obj_id = id(obj)
    if obj_id in _seen:
        return _seen[obj_id]  # Return the already-processed object (preserves cycle identity)

    # For immutable types, we can return early
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj

    # Create the new container first, register it in _seen, then populate
    if isinstance(obj, dict):
        result: dict[str, Any] = {}
        _seen[obj_id] = result  # Register before populating to handle cycles
        for k, v in obj.items():
            # Check if the value is an env var reference BEFORE key-based redaction
            if isinstance(v, str) and _is_env_var_reference(v):
                # Preserve env var references as-is
                result[k] = v
            elif isinstance(k, str) and _is_sensitive_key(k):
                # Redact the value if key is sensitive
                result[k] = "***REDACTED***"
            else:
                # Recursively redact the value
                redacted_v = redact_secrets(v, _seen=_seen)
                # Also apply value-pattern redaction to strings
                if isinstance(redacted_v, str):
                    redacted_v = _redact_value(redacted_v)
                result[k] = redacted_v
        return result

    elif isinstance(obj, list):
        result_list: list[Any] = []
        _seen[obj_id] = result_list  # Register before populating
        for item in obj:
            redacted_item = redact_secrets(item, _seen=_seen)
            # Apply value-pattern redaction to strings in lists
            if isinstance(redacted_item, str):
                redacted_item = _redact_value(redacted_item)
            result_list.append(redacted_item)
        return result_list

    else:
        # Other types (shouldn't happen in config, but handle gracefully)
        return obj


def redact_error_message(message: str, max_length: int = 500) -> str:
    """Redact secrets from an error message and truncate if needed."""
    redacted = _redact_value(message)
    if len(redacted) > max_length:
        # Truncate to max_length - len("... [truncated]") to keep total <= max_length
        suffix = "... [truncated]"
        truncate_at = max_length - len(suffix)
        if truncate_at > 0:
            return redacted[:truncate_at] + suffix
        return redacted[:max_length]
    return redacted