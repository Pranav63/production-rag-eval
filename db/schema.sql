CREATE TABLE IF NOT EXISTS query_logs (
    id SERIAL PRIMARY KEY,
    query TEXT NOT NULL,
    retrieved_chunks JSONB,
    generated_answer TEXT,
    latency_ms INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS eval_results (
    id SERIAL PRIMARY KEY,
    query_log_id INTEGER REFERENCES query_logs(id),
    faithfulness FLOAT,
    answer_relevancy FLOAT,
    context_precision FLOAT,
    context_recall FLOAT,
    llm_judge_score INTEGER,
    llm_judge_reasoning TEXT,
    evaluated_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS golden_dataset (
    id SERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    ground_truth_answer TEXT NOT NULL,
    source_paper_id TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);