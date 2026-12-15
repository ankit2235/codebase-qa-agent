"""Chunk the collected data, embed it and store it in Chroma. Usage: python -m qa_agent.index"""

import json
import sys
from collections import Counter

from qa_agent.config import PROJECT_ROOT, load_config
from qa_agent.index.chunk import chunk_code, chunk_docs, chunk_issues
from qa_agent.index.store import embed_texts, get_collection

BATCH_SIZE = 5000  # Chroma rejects bigger batches


def main() -> None:
    config = load_config()
    data_dir = PROJECT_ROOT / config["data_dir"]
    max_chars = config["index"]["max_chunk_chars"]

    def load(name: str) -> list[dict]:
        return json.loads((data_dir / name).read_text(encoding="utf-8"))

    chunks = (
        chunk_docs(load("docs.json"), max_chars)
        + chunk_code(load("code.json"), max_chars)
        + chunk_issues(load("issues.json"), "issue", max_chars)
        + chunk_issues(load("prs.json"), "pr", max_chars)
    )
    counts = Counter(c["metadata"]["source_type"] for c in chunks)
    print(f"{len(chunks)} chunks: " + ", ".join(f"{n} {kind}" for kind, n in counts.items()))

    embeddings = embed_texts([c["text"] for c in chunks])

    collection = get_collection(reset=True)
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
            embeddings=embeddings[i:i + BATCH_SIZE],
        )
    print(f"Stored {collection.count()} chunks in {config['data_dir']}/chroma")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        sys.exit(f"Error: {e.filename} not found. Run python -m qa_agent.collect first.")
