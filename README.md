# Production RAG Evaluation Framework

A production-grade Retrieval-Augmented Generation system built entirely on open-source models, with a full evaluation layer measuring retrieval and generation quality in real time. Built on ArXiv papers covering LLM research, evaluation, and alignment.

This is not a tutorial wrapper around LangChain. Every component is built from first principles with explicit architectural decisions, measurable quality gates, and a live evaluation dashboard.

Live demo: https://rag-eval-framework.fly.dev

---

## Architecture

```mermaid
flowchart TD
    A[ArXiv Papers\ncs.AI / cs.CL / cs.LG] --> B[PDF Extraction\nPyMuPDF]
    B --> C[Semantic Chunker\n512 tokens, 64 overlap\nparagraph-boundary aware]
    C --> D[BGE-M3 Embeddings\nlocal, no API cost\n1024-dim dense vectors]
    C --> E[BM25 Index\nsparse lexical index]
    D --> F[Qdrant\nhybrid search\ndense + sparse RRF fusion]
    E --> F
    F --> G[CrossEncoder Reranker\nms-marco-MiniLM-L-6-v2\nreranks top-20 to top-3]
    G --> H[LLM Generation\nLlama 3.3 70B via Groq\nOllama for local dev]
    H --> I[Response + Sources]
    I --> J[Query Logger\nPostgreSQL\nlatency and chunks and answer]
    J --> K[LLM-as-Judge\nscore 1-5 with reasoning]
    K --> L[Evaluation Dashboard\nStreamlit + Plotly\nlive metric trends]
```

---

## Evaluation Results

Evaluated on 10 queries across RAG, retrieval, and LLM research topics.

| Metric | Value |
|---|---|
| Avg LLM Judge Score | 3.6 / 5 |
| Queries scoring 4 or 5 | 60% |
| Corpus-relevant queries | 7 / 10 |
| Avg query latency | ~950ms |
| Retrieval candidates | 20 |
| Final chunks after rerank | 3 |
| Corpus size | 73 papers, 73 indexed chunks |

Queries on topics underrepresented in the corpus (RLHF, PagedAttention, CrossEncoder internals) scored 1/5 — the evaluation layer correctly surfaced corpus gaps rather than hallucinating answers. This is the expected behavior of a well-instrumented RAG system.

---

## What This Measures

Most RAG systems ship without any quality instrumentation. This project treats evaluation as a first-class concern, not an afterthought.

| Metric | What It Catches |
|---|---|
| LLM Judge Score (1-5) | Overall answer quality with explicit reasoning |
| Faithfulness | Answer claims not supported by retrieved context |
| Answer Relevancy | Response that drifts from the actual question |
| Context Precision | Irrelevant chunks retrieved and passed to LLM |
| Context Recall | Relevant information missed during retrieval |

---

## Stack

| Layer | Technology | Decision |
|---|---|---|
| Embeddings | BGE-M3 (BAAI) | Scores 64.3 on MTEB vs 62.3 for OpenAI ada-002, fully local, zero API cost |
| Vector DB | Qdrant Cloud | Native hybrid search, better filtering than ChromaDB, production-ready |
| Sparse Index | BM25 via token hashing | Lexical matching catches exact terminology dense embeddings miss |
| Reranker | CrossEncoder ms-marco-MiniLM | Full attention over query-document pairs, reranks top-20 to top-3 |
| LLM local | Llama 3.1 8B via Ollama | Full offline capability, no API dependency during development |
| LLM prod | Llama 3.3 70B via Groq | Fast open-source inference, same model family, free tier sufficient |
| Logging | PostgreSQL on Fly.io | Persistent query and eval history, queryable for trend analysis |
| Dashboard | Streamlit + Plotly | Live metric visualization |
| Deployment | Fly.io | Free tier, Singapore region, auto-sleep when idle |

---

## Architectural Decisions

### Why BGE-M3 over OpenAI Embeddings

OpenAI text-embedding-3-small scores 62.3 on MTEB. BGE-M3 scores 64.3 on the same benchmark and runs locally with no per-token cost. For a system ingesting hundreds of papers and running continuous evaluation, the cost differential is material. BGE-M3 also uses asymmetric retrieval — queries are prefixed with "query:" while documents are embedded as-is, which measurably improves retrieval precision on technical corpora.

### Why Hybrid Search over Pure Dense Retrieval

Dense retrieval excels at semantic similarity but underperforms on exact terminology — paper IDs, author names, specific technical terms like "GRPO" or "PagedAttention". BM25 catches these precisely. Hybrid search with reciprocal rank fusion combines both signals and consistently outperforms either approach alone on domain-specific technical corpora.

### Why a Reranker

The embedding model retrieves top-20 candidates by approximate nearest neighbor search — fast but imprecise at the margin. A CrossEncoder reranker evaluates all 20 candidates with full attention over the query-document pair, producing a significantly more accurate relevance score. The cost is roughly 50ms additional latency. The precision improvement on technical questions justifies it.

### Why Direct API Calls over LangChain

LangChain abstractions obscure what is actually happening at each step, which matters when debugging retrieval quality or explaining architectural decisions in production. Every step here — embedding, search, reranking, generation, evaluation — is explicit Python. This makes the codebase auditable and the decisions defensible.

### Why Groq for Hosted Inference

Groq runs open-source Llama models on custom LPU hardware at 300+ tokens per second. Free tier is sufficient for this workload. Using the same model family locally (Ollama) and in production (Groq) keeps behavior consistent across environments.

---

## Repository Structure

```
production-rag-eval/
├── ingestion/
│   ├── scraper.py          # ArXiv downloader, PDF text extraction
│   ├── chunker.py          # Paragraph-aware chunking with overlap
│   └── indexer.py          # BGE-M3 embedding + Qdrant upsert
├── retrieval/
│   ├── embedder.py         # BGE-M3 wrapper, query vs document asymmetry
│   ├── searcher.py         # Hybrid search: dense + sparse RRF fusion
│   └── reranker.py         # CrossEncoder reranking
├── generation/
│   └── generator.py        # Groq and Ollama LLM, prompt construction
├── evaluation/
│   ├── ragas_eval.py       # RAGAS metric computation
│   ├── llm_judge.py        # LLM-as-judge scoring with rubric
│   └── golden_dataset.py   # Test Q&A pair generation
├── dashboard/
│   └── app.py              # Streamlit evaluation dashboard
├── db/
│   ├── schema.sql          # PostgreSQL schema
│   └── logger.py           # Query and eval logging
├── scripts/
│   ├── test_pipeline.sh    # End-to-end pipeline test
│   └── seed_queries.sh     # Seed evaluation dataset
├── docs/
│   └── adr/                # Architecture decision records
├── Dockerfile
├── fly.toml
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Local Setup

Prerequisites: Docker, Python 3.11+, Ollama (optional for local LLM)

```bash
git clone https://github.com/Pranav63/production-rag-eval
cd production-rag-eval

cp .env.example .env
# fill in GROQ_API_KEY at minimum — get free key at console.groq.com

pip install -r requirements.txt

# start local Qdrant and Postgres
docker-compose up -d

# ingest papers — downloads ~73 ArXiv PDFs, embeds with BGE-M3, indexes to Qdrant
python -m ingestion.scraper
python -m ingestion.indexer

# run the dashboard
streamlit run dashboard/app.py
```

For fully local setup with no API keys:

```bash
ollama pull llama3.1:8b
# set LLM_PROVIDER=ollama in .env
streamlit run dashboard/app.py
```
---
## Dashboard results:

### Query Page
![1778332950932](image/README/1778332950932.png)

### Evaluation Metrics
![1778332828506](image/README/1778332828506.png)

### Query History
![1778332995972](image/README/1778332995972.png)
---

## Production Deployment

This project deploys to Fly.io with Qdrant Cloud for vector storage and Fly Postgres for eval logging.

### Infrastructure

| Component | Service | Notes |
|---|---|---|
| App hosting | Fly.io | sin region, 2GB RAM, auto-sleep |
| Vector DB | Qdrant Cloud | Free tier, 1GB storage |
| Relational DB | Fly Postgres | Managed, attached to app |
| LLM inference | Groq API | Free tier, Llama 3.3 70B |

### Deploy from scratch

```bash
# 1. install fly cli
brew install flyctl
flyctl auth signup

# 2. create app
flyctl launch --no-deploy

# 3. create and attach postgres
flyctl postgres create --name rag-eval-db --region sin
flyctl machine start <machine-id> -a rag-eval-db
flyctl postgres attach rag-eval-db --app rag-eval-framework

# 4. set secrets
flyctl secrets set \
  QDRANT_URL=your_qdrant_cloud_url \
  QDRANT_API_KEY=your_qdrant_api_key \
  GROQ_API_KEY=your_groq_api_key \
  LLM_PROVIDER=groq \
  GROQ_MODEL=llama-3.3-70b-versatile \
  EMBED_MODEL=BAAI/bge-m3 \
  QDRANT_COLLECTION=arxiv_rag \
  --app rag-eval-framework

# 5. index papers into cloud Qdrant (run locally with QDRANT_URL set in .env)
python -m ingestion.scraper
python -m ingestion.indexer

# 6. deploy
flyctl deploy --app rag-eval-framework
```

---

## Background

Built to demonstrate production-grade RAG engineering — not API wrappers, not notebook experiments. The evaluation layer, hybrid retrieval, and explicit architectural decisions reflect patterns from building RAG systems at scale in enterprise environments.

Related production work: Text-to-SQL platform (85% execution accuracy, 75+ tables), multi-agent document validation system (5,000+ users), Kubernetes incident diagnosis agent (70% MTTR reduction).
