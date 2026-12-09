"""Fake retriever module for testing."""

from __future__ import annotations

from rag_score.adapters.base import CallableRetrieverAdapter
from rag_score.core.types import RetrievedChunk


async def _fake_retrieve(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    if "refund" in query.lower():
        return [
            RetrievedChunk(doc_id="doc_9", text="irrelevant"),
            RetrievedChunk(doc_id="doc_1", text="Refunds within 30 days."),
            RetrievedChunk(doc_id="doc_2", text="Refund process details."),
        ][:top_k]
    return [RetrievedChunk(doc_id="doc_7", text="Click forgot password.")][:top_k]


fake_retriever = CallableRetrieverAdapter(_fake_retrieve)