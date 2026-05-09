import os
import json
from pathlib import Path
from loguru import logger
from tqdm import tqdm
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    SparseVectorParams,
    SparseIndexParams,
)
from sentence_transformers import SentenceTransformer

from ingestion.scraper import extract_text_from_pdf
from ingestion.chunker import chunk_paper

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "arxiv_rag")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
METADATA_FILE = Path("data/metadata.json")


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def get_embedder() -> SentenceTransformer:
    logger.info(f"Loading embedding model: {EMBED_MODEL}")
    return SentenceTransformer(EMBED_MODEL)


def create_collection(client: QdrantClient, collection_name: str, vector_size: int = 1024):
    """
    Create collection with both dense and sparse vectors.
    Dense = BGE-M3 semantic embeddings
    Sparse = BM25 lexical index
    This enables hybrid search — the key architectural decision.
    """
    existing = [c.name for c in client.get_collections().collections]
    if collection_name in existing:
        logger.info(f"Collection '{collection_name}' already exists, skipping creation")
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=False)
            )
        },
    )
    logger.info(f"Created collection '{collection_name}' with dense + sparse vectors")


def embed_chunks(embedder: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """Batch embed for efficiency — don't embed one at a time."""
    embeddings = embedder.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,  # cosine similarity needs normalized vectors
    )
    return embeddings.tolist()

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

def index_papers(papers_metadata: list[dict], client: QdrantClient, embedder: SentenceTransformer):
    """
    Full ingestion pipeline:
    1. Extract text from each PDF
    2. Chunk it
    3. Embed chunks (dense)
    4. Build sparse vectors
    5. Upsert to Qdrant
    """
    all_points = []
    point_id = 0

    for paper in tqdm(papers_metadata, desc="Processing papers"):
        pdf_path = paper.get("pdf_path")
        if not pdf_path or not Path(pdf_path).exists():
            logger.warning(f"PDF not found for {paper['paper_id']}, skipping")
            continue

        try:
            text = extract_text_from_pdf(pdf_path)
            if len(text) < 200:
                logger.warning(f"Extracted text too short for {paper['paper_id']}, skipping")
                continue

            chunks = chunk_paper(text, paper)
            if not chunks:
                continue

            texts = [c.text for c in chunks]
            dense_vectors = embed_chunks(embedder, texts)

            for chunk, dense_vec in zip(chunks, dense_vectors):
                sparse_vec = build_sparse_vector(chunk.text)

                all_points.append(PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vec,
                        "sparse": sparse_vec,
                    },
                    payload={
                        "text": chunk.text,
                        "paper_id": chunk.paper_id,
                        "title": chunk.title,
                        "chunk_index": chunk.chunk_index,
                        "token_count": chunk.token_count,
                        **chunk.metadata,
                    }
                ))
                point_id += 1

        except Exception as e:
            logger.error(f"Failed to process {paper['paper_id']}: {e}")
            continue

    logger.info(f"Upserting {len(all_points)} chunks to Qdrant...")

    # batch upsert — don't send 10k points in one request
    batch_size = 100
    for i in tqdm(range(0, len(all_points), batch_size), desc="Upserting to Qdrant"):
        batch = all_points[i:i + batch_size]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)

    logger.info(f"Indexing complete. {len(all_points)} chunks indexed.")
    return len(all_points)


if __name__ == "__main__":
    with open(METADATA_FILE) as f:
        papers_metadata = json.load(f)

    logger.info(f"Loaded metadata for {len(papers_metadata)} papers")

    client = get_qdrant_client()
    embedder = get_embedder()

    # BGE-M3 produces 1024-dim vectors
    create_collection(client, COLLECTION_NAME, vector_size=1024)
    total = index_papers(papers_metadata, client, embedder)

    logger.info(f"Done. {total} chunks available for retrieval.")
    
    # sanity check
    info = client.get_collection(COLLECTION_NAME)
    logger.info(f"Collection stats: {info.points_count} points in Qdrant")