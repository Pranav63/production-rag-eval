from sentence_transformers import CrossEncoder
from loguru import logger

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        logger.info(f"Loading reranker: {RERANKER_MODEL}")
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def rerank(query: str, chunks: list[dict], top_n: int = 5) -> list[dict]:
    """
    CrossEncoder reranker: evaluates query-document pairs jointly.

    Unlike the bi-encoder (BGE-M3) which embeds query and document
    independently and compares vectors, the CrossEncoder sees both
    simultaneously — full attention over the pair.

    This is slower (can't pre-compute document vectors) but significantly
    more accurate for ranking. We use it only on the top-20 candidates
    from hybrid search, not the full index.

    Latency cost: ~50ms for 20 candidates on CPU. Worth it.
    """
    if not chunks:
        return []

    reranker = get_reranker()

    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = reranker.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    top = reranked[:top_n]

    logger.info(
        f"Reranked {len(chunks)} → {top_n} chunks. "
        f"Top score: {top[0]['rerank_score']:.3f}, "
        f"Bottom: {top[-1]['rerank_score']:.3f}"
    )
    return top