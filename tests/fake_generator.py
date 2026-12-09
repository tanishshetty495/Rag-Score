"""Fake generator module for testing."""

from __future__ import annotations

from rag_score.adapters.base import CallableGeneratorAdapter
from rag_score.core.types import RetrievedChunk


async def _fake_generate(query: str, context: list[RetrievedChunk]) -> str:
    return f"Answer using {len(context)} retrieved chunks."


fake_generator = CallableGeneratorAdapter(_fake_generate)