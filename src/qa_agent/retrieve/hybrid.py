"""Hybrid search: merge vector and BM25 results with Reciprocal Rank Fusion (RRF)."""

from qa_agent.index.search import search as vector_search
from qa_agent.retrieve.bm25 import search as bm25_search

# 60 is the constant from the original RRF paper. It keeps a single list's
# top result from outweighing a chunk that both lists rank fairly high.
RRF_K = 60
CANDIDATES = 20  # results taken from each method before merging


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int) -> list[dict]:
    """Merge ranked lists. Each chunk scores the sum of 1 / (RRF_K + rank) over the lists it is in."""
    scores, chunks = {}, {}
    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (RRF_K + rank)
            chunks.setdefault(chunk["id"], chunk)
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [{**chunks[chunk_id], "score": scores[chunk_id]} for chunk_id in best]


def search(query: str, k: int = 5, source_types: list[str] | None = None) -> list[dict]:
    """Return the k best chunks by combining meaning-based and keyword search."""
    return reciprocal_rank_fusion(
        [vector_search(query, CANDIDATES, source_types), bm25_search(query, CANDIDATES, source_types)], k
    )
