"""Keyword search with BM25 over the same chunks that are stored in Chroma."""

import heapq
import re
from functools import cache

from rank_bm25 import BM25Okapi

from qa_agent.index.store import get_collection


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in re.findall(r"\w+", text.lower()):
        tokens.append(word)
        # Also index the parts of snake_case names, so "guess format" can match `_guess_format`.
        parts = [part for part in word.split("_") if part]
        if len(parts) > 1:
            tokens += parts
    return tokens


@cache
def _index() -> tuple[BM25Okapi, list[dict]]:
    # Built in memory from Chroma, so keyword and vector search always cover the same chunks.
    stored = get_collection().get(include=["documents", "metadatas"])
    chunks = [
        {"id": chunk_id, "text": text, "metadata": metadata}
        for chunk_id, text, metadata in zip(stored["ids"], stored["documents"], stored["metadatas"])
    ]
    return BM25Okapi([tokenize(chunk["text"]) for chunk in chunks]), chunks


def search(query: str, k: int = 5, source_types: list[str] | None = None) -> list[dict]:
    """Return the k chunks that best match the query's exact words, best first, optionally of given types only."""
    bm25, chunks = _index()
    scores = bm25.get_scores(tokenize(query))
    candidates = [
        i for i, chunk in enumerate(chunks)
        if not source_types or chunk["metadata"]["source_type"] in source_types
    ]
    best = heapq.nlargest(k, candidates, key=lambda i: scores[i])
    return [{**chunks[i], "score": float(scores[i])} for i in best]
