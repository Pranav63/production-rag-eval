import os
import json
import psycopg2
from psycopg2.extras import RealDictCursor
from loguru import logger
from dotenv import load_dotenv
from contextlib import contextmanager

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", 5432)),
    "user": os.getenv("POSTGRES_USER", "raguser"),
    "password": os.getenv("POSTGRES_PASSWORD", "ragpass"),
    "dbname": os.getenv("POSTGRES_DB", "rageval"),
}


@contextmanager
def get_connection():
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        conn = psycopg2.connect(database_url)
    else:
        conn = psycopg2.connect(**DB_CONFIG)
    try:
        yield conn
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()


def log_query(
    query: str,
    retrieved_chunks: list[dict],
    generated_answer: str,
    latency_ms: int,
) -> int:
    """
    Log every query with its retrieved chunks and generated answer.
    Returns the query_log_id for linking eval results later.
    """
    chunks_payload = [
        {
            "text": c["text"][:500],  # truncate for storage
            "paper_id": c.get("paper_id", ""),
            "title": c.get("title", ""),
            "rerank_score": c.get("rerank_score", 0.0),
        }
        for c in retrieved_chunks
    ]

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO query_logs (query, retrieved_chunks, generated_answer, latency_ms)
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (query, json.dumps(chunks_payload), generated_answer, latency_ms),
            )
            query_log_id = cur.fetchone()[0]

    logger.info(f"Logged query #{query_log_id}: '{query[:60]}'")
    return query_log_id


def log_eval_result(
    query_log_id: int,
    faithfulness: float,
    answer_relevancy: float,
    context_precision: float,
    context_recall: float,
    llm_judge_score: int,
    llm_judge_reasoning: str,
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO eval_results (
                    query_log_id, faithfulness, answer_relevancy,
                    context_precision, context_recall,
                    llm_judge_score, llm_judge_reasoning
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    query_log_id,
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                    llm_judge_score,
                    llm_judge_reasoning,
                ),
            )

    logger.info(f"Logged eval for query #{query_log_id} — faithfulness: {faithfulness:.3f}")


def get_recent_queries(limit: int = 50) -> list[dict]:
    with get_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT q.id, q.query, q.generated_answer, q.latency_ms, q.created_at,
                       e.faithfulness, e.answer_relevancy, e.context_precision,
                       e.context_recall, e.llm_judge_score
                FROM query_logs q
                LEFT JOIN eval_results e ON e.query_log_id = q.id
                ORDER BY q.created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            return [dict(row) for row in cur.fetchall()]


def get_metric_trends() -> list[dict]:
    """Aggregate daily metric averages for dashboard trend charts."""
    with get_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    DATE(e.evaluated_at) as date,
                    AVG(e.faithfulness) as avg_faithfulness,
                    AVG(e.answer_relevancy) as avg_relevancy,
                    AVG(e.context_precision) as avg_precision,
                    AVG(e.context_recall) as avg_recall,
                    AVG(e.llm_judge_score) as avg_judge_score,
                    COUNT(*) as total_queries
                FROM eval_results e
                GROUP BY DATE(e.evaluated_at)
                ORDER BY date DESC
                LIMIT 30
                """,
            )
            return [dict(row) for row in cur.fetchall()]