import os
from loguru import logger
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    NamedVector,
    NamedSparseVector,
    SparseVector,
    FusionQuery,
    Prefetch,
    Fusion,
)

from retrieval.embedder import embed_query, build_sparse_vector

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "arxiv_rag")

_client = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return _client


def hybrid_search(
    query: str,
    top_k: int = 20,
) -> list[dict]:
    """
    Hybrid search: dense (semantic) + sparse (lexical) with RRF fusion.

    Why top_k=20 here and not 5?
    We retrieve 20 candidates and pass them to the reranker.
    The reranker then selects the best 5 with full attention over query+document.
    Retrieving only 5 directly would miss relevant chunks that ranked lower
    on embedding similarity but are highly relevant by content.
    """
    client = get_client()

    dense_vector = embed_query(query)
    sparse_vector = build_sparse_vector(query)

    try:
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                Prefetch(
                    query=dense_vector,
                    using="dense",
                    limit=20,
                ),
                Prefetch(
                    query=SparseVector(
                        indices=sparse_vector["indices"],
                        values=sparse_vector["values"],
                    ),
                    using="sparse",
                    limit=20,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),  # reciprocal rank fusion
            limit=top_k,
            with_payload=True,
        )
    except Exception as e:
        logger.error(f"Hybrid search failed: {e}, falling back to dense only")
        results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=("dense", dense_vector),
            limit=top_k,
            with_payload=True,
        )

    chunks = []
    for point in results.points if hasattr(results, "points") else results:
        payload = point.payload or {}
        chunks.append({
            "text": payload.get("text", ""),
            "paper_id": payload.get("paper_id", ""),
            "title": payload.get("title", ""),
            "chunk_index": payload.get("chunk_index", 0),
            "score": point.score,
            "authors": payload.get("authors", []),
            "published": payload.get("published", ""),
        })

    logger.info(f"Retrieved {len(chunks)} candidates for query: '{query[:60]}...'")
    return chunks


def dense_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Pure dense search. Used for comparison/ablation against hybrid.
    Knowing when hybrid beats dense and by how much is interview-worthy.
    """
    client = get_client()
    dense_vector = embed_query(query)

    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=("dense", dense_vector),
        limit=top_k,
        with_payload=True,
    )

    chunks = []
    for point in results:
        payload = point.payload or {}
        chunks.append({
            "text": payload.get("text", ""),
            "paper_id": payload.get("paper_id", ""),
            "title": payload.get("title", ""),
            "chunk_index": payload.get("chunk_index", 0),
            "score": point.score,
            "authors": payload.get("authors", []),
            "published": payload.get("published", ""),
        })

    return chunks