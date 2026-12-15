"""The embedding model and the Chroma collection, shared by indexing and search."""

from functools import cache

import chromadb
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as transformers_logging

from qa_agent.config import PROJECT_ROOT, load_config

COLLECTION = "chunks"
# BGE models retrieve better when the short query carries this instruction.
# Chunks are embedded without it.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@cache
def _model() -> SentenceTransformer:
    transformers_logging.disable_progress_bar()
    name = load_config()["index"]["embedding_model"]
    # Load from the local cache to skip a network check on every run; download only the first time.
    try:
        return SentenceTransformer(name, local_files_only=True)
    except OSError:
        return SentenceTransformer(name)


def embed_texts(texts: list[str]) -> list[list[float]]:
    # Normalized vectors make cosine similarity a plain dot product.
    vectors = _model().encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 100)
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    return embed_texts([QUERY_PREFIX + query])[0]


def get_collection(reset: bool = False) -> chromadb.Collection:
    """Open the persistent Chroma collection. With reset=True, start it empty."""
    path = PROJECT_ROOT / load_config()["data_dir"] / "chroma"
    client = chromadb.PersistentClient(path=str(path))
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except chromadb.errors.NotFoundError:
            pass
    return client.get_or_create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
