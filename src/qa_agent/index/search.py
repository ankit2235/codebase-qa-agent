"""Search the Chroma index by meaning. Usage: python -m qa_agent.index.search "your query" """

import sys

from qa_agent.index.store import embed_query, get_collection


def search(query: str, k: int = 5, source_types: list[str] | None = None) -> list[dict]:
    """Return the k chunks closest in meaning to the query, best first, optionally of given types only."""
    where = {"source_type": {"$in": source_types}} if source_types else None
    result = get_collection().query(query_embeddings=[embed_query(query)], n_results=k, where=where)
    return [
        {"id": chunk_id, "text": text, "metadata": metadata, "score": 1 - distance}
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m qa_agent.index.search "your query"')

    for rank, hit in enumerate(search(" ".join(sys.argv[1:])), start=1):
        metadata = hit["metadata"]
        label = metadata.get("name") or metadata.get("title")
        preview = " ".join(hit["text"].split("\n", 1)[-1].split())[:150]
        print(f"[{rank}] {metadata['source_type']} | {label} | score {hit['score']:.3f}")
        print(f"    {metadata['url']}")
        print(f"    {preview}\n")


if __name__ == "__main__":
    main()
