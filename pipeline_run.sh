#!/bin/bash

echo "Testing full RAG pipeline..."

python -c "
import time
from retrieval.searcher import hybrid_search
from retrieval.reranker import rerank
from generation.generator import generate
from db.logger import log_query, log_eval_result
from evaluation.llm_judge import llm_judge

query = 'what is faithfulness in RAG evaluation'

start = time.time()
candidates = hybrid_search(query, top_k=20)
chunks = rerank(query, candidates, top_n=3)
result = generate(query, chunks)
latency = int((time.time() - start) * 1000)

print(f'Latency: {latency}ms')
print(f'Model: {result[\"model\"]} via {result[\"provider\"]}')
print(f'Answer:\n{result[\"answer\"]}')
print()

query_log_id = log_query(query, chunks, result['answer'], latency)
print(f'Logged to Postgres: query #{query_log_id}')

judge = llm_judge(query, chunks, result['answer'])
print(f'Judge score: {judge[\"score\"]}/5')
print(f'Reasoning: {judge[\"reasoning\"]}')

log_eval_result(
    query_log_id=query_log_id,
    faithfulness=0.0,
    answer_relevancy=0.0,
    context_precision=0.0,
    context_recall=0.0,
    llm_judge_score=judge['score'],
    llm_judge_reasoning=judge['reasoning'],
)
print(f'Eval logged for query #{query_log_id}')
"