```markdown
# Production RAG Evaluation Framework

A production-grade Retrieval-Augmented Generation system built on open-source models, with a full evaluation layer measuring retrieval and generation quality in real time. Built on ArXiv papers covering LLM research, evaluation, and alignment.

This is not a tutorial wrapper around LangChain. Every component is built from first principles with explicit architectural decisions, measurable quality gates, and a live evaluation dashboard.

---

## Architecture

```mermaid
flowchart TD
    A[ArXiv Papers\ncs.AI / cs.CL / cs.LG] --> B[PDF Extraction\nPyMuPDF]
    B --> C[Semantic Chunker\n512 tokens, 64 overlap\nparagraph-boundary aware]
    C --> D[BGE-M3 Embeddings\nlocal, no API cost\n1024-dim dense vectors]
    C --> E[BM25 Index\nsparse lexical index\nrank-bm25]
    D --> F[Qdrant\nhybrid search\ndense + sparse fusion]
    E --> F
    F --> G[CrossEncoder Reranker\nms-marco-MiniLM-L-6-v2\nreranks top-20 → top-5]
    G --> H[LLM Generation\nLlama 3.1 8B via Groq\nOllama for local dev]
    H --> I[Response + Sources]

    I --> J[Query Logger\nPostgreSQL\nlatency · chunks · answer]
    J --> K[RAGAS Evaluation\nfaithfulness\nanswer relevancy\ncontext precision\ncontext recall]
    K --> L[LLM-as-Judge\nscore 1-5\nreasoning logged]
    L --> M[Evaluation Dashboard\nStreamlit + Plotly\nlive metric trends]
```

---

## What This Measures

Most RAG systems ship without any quality instrumentation. This project treats evaluation as a first-class concern, not an afterthought.

Every query is scored across four dimensions:

| Metric | What It Catches |
|---|---|
| Faithfulness | Answer claims not supported by retrieved context |
| Answer Relevancy | Response that drifts from the actual question |
| Context Precision | Irrelevant chunks being retrieved and passed to the LLM |
| Context Recall | Relevant information missed during retrieval |

A secondary LLM-as-judge layer scores answers 1-5 with explicit reasoning, providing a human-interpretable quality signal independent of RAGAS metrics.

---

## Stack

| Layer | Technology | Decision |
|---|---|---|
| Embeddings | BGE-M3 (BAAI) | Outperforms OpenAI ada-002 on MTEB, fully local, zero API cost |
| Vector DB | Qdrant | Native hybrid search, better filtering than ChromaDB, production-ready |
| Sparse Index | BM25 (rank-bm25) | Lexical matching catches exact terminology that dense embeddings miss |
| Reranker | CrossEncoder ms-marco-MiniLM | Reranks top-20 candidates to top-5, significant precision improvement |
| LLM (local) | Llama 3.1 8B via Ollama | Full offline capability, no API dependency during development |
| LLM (prod) | Llama 3.1 8B via Groq | Same model, hosted inference, fast enough for interactive use |
| Evaluation | RAGAS | Industry-standard RAG evaluation metrics |
| Logging | PostgreSQL | Persistent query and eval history, queryable for trend analysis |
| Dashboard | Streamlit + Plotly | Live metric visualization without frontend overhead |

---

## Architectural Decisions

### Why BGE-M3 over OpenAI Embeddings

OpenAI text-embedding-3-small scores 62.3 on MTEB. BGE-M3 scores 64.3 on the same benchmark and runs locally with no per-token cost. For a system ingesting hundreds of papers and running continuous evaluation, the cost differential is material. BGE-M3 also supports 8192 token context vs 8191 for OpenAI — effectively identical, but without the API dependency.

### Why Hybrid Search over Pure Dense Retrieval

Dense retrieval excels at semantic similarity but underperforms on exact terminology — paper IDs, author names, specific technical terms like "GRPO" or "PagedAttention". BM25 catches these precisely. Hybrid search with reciprocal rank fusion combines both signals and consistently outperforms either approach alone, particularly on domain-specific technical corpora.

### Why a Reranker

The embedding model retrieves top-20 candidates by approximate nearest neighbor search — fast but imprecise at the margin. A CrossEncoder reranker evaluates all 20 candidates with full attention over the query-document pair, producing a much more accurate relevance score. The cost is ~50ms additional latency. The precision improvement on technical questions is significant enough to justify it.

### Why Direct API Calls over LangChain

LangChain abstractions are useful for rapid prototyping. They obscure what is actually happening at each step, which matters when you are debugging retrieval quality or explaining architectural decisions. Every step here — embedding, search, reranking, generation, evaluation — is explicit Python. This also makes the codebase significantly easier for someone unfamiliar with the project to audit.

### Why Groq for Hosted Inference

Groq runs the same Llama 3.1 8B used locally via Ollama. This means local and production behavior are identical — same model, same weights, different runtime. Alternatives like Together AI or Replicate introduce model inconsistency between environments. Groq's free tier is sufficient for this workload.

---

## Repository Structure

```
production-rag-eval/
├── ingestion/
│   ├── scraper.py          # ArXiv paper downloader, PDF extraction
│   ├── chunker.py          # Paragraph-aware chunking with overlap
│   └── indexer.py          # BGE-M3 embedding + Qdrant ingestion
├── retrieval/
│   ├── embedder.py         # BGE-M3 wrapper
│   ├── searcher.py         # Hybrid search: dense + BM25 fusion
│   └── reranker.py         # CrossEncoder reranking
├── generation/
│   └── generator.py        # Groq / Ollama LLM with prompt construction
├── evaluation/
│   ├── ragas_eval.py       # RAGAS metric computation
│   ├── llm_judge.py        # LLM-as-judge scoring
│   └── golden_dataset.py   # Test Q&A pair generation
├── dashboard/
│   └── app.py              # Streamlit evaluation dashboard
├── db/
│   ├── schema.sql          # PostgreSQL schema
│   └── logger.py           # Query and eval logging
├── docs/
│   └── adr/                # Architecture decision records
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Local Setup

**Prerequisites:** Docker, Python 3.11+, Ollama (optional for local LLM)

```bash
git clone https://github.com/Pranav63/production-rag-eval
cd production-rag-eval

cp .env.example .env
# fill in GROQ_API_KEY at minimum

pip install -r requirements.txt

docker-compose up -d

# ingest papers (downloads ~200 ArXiv PDFs, takes 10-15 mins)
python -m ingestion.scraper
python -m ingestion.indexer

# run the app
streamlit run dashboard/app.py
```

**For fully local setup (no API keys):**
```bash
ollama pull llama3.1:8b
# set LLM_PROVIDER=ollama in .env
streamlit run dashboard/app.py
```

---

## Evaluation Dashboard

The dashboard surfaces four panels:

- **Live query interface** — ask questions, see retrieved chunks and sources
- **RAGAS metric trends** — faithfulness, relevancy, precision, recall over time
- **LLM judge scores** — distribution of 1-5 quality scores with reasoning
- **Retrieval analytics** — latency percentiles, cache hit rate, chunk source distribution

---

## Current Results

*To be populated after evaluation runs on golden dataset.*

| Metric | Score |
|---|---|
| Faithfulness | — |
| Answer Relevancy | — |
| Context Precision | — |
| Context Recall | — |
| Avg LLM Judge Score | — |
| Avg Query Latency | — |

---

## Background

This project was built to demonstrate production-grade RAG engineering — not API wrappers, not notebook experiments. The evaluation layer, hybrid retrieval, and explicit architectural decisions reflect patterns from building RAG systems at scale in enterprise environments.

Related production work: Text-to-SQL platform (85% execution accuracy, 75+ tables), multi-agent document validation system (5,000+ users), Kubernetes incident diagnosis agent (70% MTTR reduction).
```