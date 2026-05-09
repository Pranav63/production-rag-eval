import os
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")

# module-level singleton — load once, reuse everywhere
# loading this model takes ~3s, you don't want it happening per request
_embedder = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        logger.info(f"Loading embedder: {EMBED_MODEL}")
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def embed_query(query: str) -> list[float]:
    """
    Embed a single query string.
    BGE-M3 expects queries prefixed with 'query: ' for asymmetric retrieval —
    documents are embedded as-is, queries get this prefix.
    This is specific to BGE models and meaningfully improves retrieval quality.
    """
    embedder = get_embedder()
    prefixed = f"query: {query}"
    vector = embedder.encode(
        prefixed,
        normalize_embeddings=True,
    )
    return vector.tolist()


def embed_documents(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """
    Batch embed documents. No prefix for documents — asymmetric retrieval.
    normalize_embeddings=True required for cosine similarity to work correctly.
    """
    embedder = get_embedder()
    vectors = embedder.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return vectors.tolist()


def build_sparse_vector(text: str) -> dict:
    """
    Build sparse vector for BM25-style lexical matching.
    Indices must be unique — Qdrant validation requirement.
    When hash collision occurs, we sum the weights.
    """
    import hashlib
    from collections import Counter, defaultdict

    tokens = text.lower().split()
    token_counts = Counter(tokens)

    # accumulate weights per index to handle hash collisions
    index_weights = defaultdict(float)
    for token, count in token_counts.items():
        token_idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % 100000
        index_weights[token_idx] += float(count)

    indices = list(index_weights.keys())
    values = list(index_weights.values())

    return {"indices": indices, "values": values}