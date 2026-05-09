#!/bin/bash

echo "Seeding evaluation queries..."

python -c "
import time
from retrieval.searcher import hybrid_search
from retrieval.reranker import rerank
from generation.generator import generate
from db.logger import log_query, log_eval_result
from evaluation.llm_judge import llm_judge

queries = [
    'What is faithfulness in RAG evaluation?',
    'How does RAGAS measure context precision?',
    'What are the main causes of hallucination in large language models?',
    'How does retrieval augmented generation reduce knowledge staleness?',
    'What is the difference between dense and sparse retrieval?',
    'How does a CrossEncoder reranker improve retrieval quality?',
    'What is RLHF and how is it used to align language models?',
    'What are the limitations of BM25 for semantic search?',
    'How does PagedAttention improve LLM inference efficiency?',
    'What metrics are used to evaluate embedding model quality?',
]

for i, query in enumerate(queries):
    print(f'[{i+1}/{len(queries)}] {query}')
    try:
        start = time.time()
        candidates = hybrid_search(query, top_k=20)
        chunks = rerank(query, candidates, top_n=3)
        result = generate(query, chunks)
        latency = int((time.time() - start) * 1000)

        query_log_id = log_query(query, chunks, result['answer'], latency)
        judge = llm_judge(query, chunks, result['answer'])

        log_eval_result(
            query_log_id=query_log_id,
            faithfulness=0.0,
            answer_relevancy=0.0,
            context_precision=0.0,
            context_recall=0.0,
            llm_judge_score=judge['score'],
            llm_judge_reasoning=judge['reasoning'],
        )

        print(f'    Judge: {judge[\"score\"]}/5 | Latency: {latency}ms')
        time.sleep(3)  # respect groq rate limits

    except Exception as e:
        print(f'    FAILED: {e}')
        time.sleep(5)
        continue

print()
print('Done. Check dashboard at http://localhost:8501')
"