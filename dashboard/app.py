import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retrieval.searcher import hybrid_search
from retrieval.reranker import rerank
from generation.generator import generate
from db.logger import log_query, log_eval_result, get_recent_queries, get_metric_trends
from evaluation.llm_judge import llm_judge

st.set_page_config(
    page_title="RAG Evaluation Dashboard",
    page_icon=None,
    layout="wide",
)

st.markdown("""
<style>
    .metric-card {
        background-color: #1e1e1e;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #333;
    }
    .score-high { color: #4caf50; font-weight: bold; }
    .score-mid  { color: #ff9800; font-weight: bold; }
    .score-low  { color: #f44336; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("RAG Eval Framework")
    st.caption("ArXiv LLM Research Corpus")
    st.divider()
    top_k = st.slider("Retrieval candidates", 10, 30, 20)
    top_n = st.slider("Chunks after rerank", 1, 5, 3)
    run_judge = st.toggle("Run LLM judge", value=True)
    st.divider()
    st.caption("Stack: BGE-M3 + Qdrant + Llama 3.3 70B")
    st.caption("Retrieval: Dense + Sparse + CrossEncoder")


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["Query", "Metrics Dashboard", "Query History"])


# ── Tab 1: Query Interface ────────────────────────────────────────────────────

with tab1:
    st.header("Query the RAG System")

    query = st.text_input(
        "Ask a question about LLM research",
        placeholder="e.g. What are the main approaches to reducing hallucination in RAG systems?",
    )

    run = st.button("Run Query", type="primary")

    if run and query:
        with st.spinner("Retrieving and generating..."):
            start = time.time()
            candidates = hybrid_search(query, top_k=top_k)
            chunks = rerank(query, candidates, top_n=top_n)
            result = generate(query, chunks)
            latency = int((time.time() - start) * 1000)

        # answer
        st.subheader("Answer")
        st.write(result["answer"])
        st.caption(f"Model: {result['model']} via {result['provider']}  |  Latency: {latency}ms")

        # sources
        st.subheader("Retrieved Sources")
        for i, chunk in enumerate(chunks):
            with st.expander(f"[{i+1}] {chunk['title'][:90]}  —  rerank score: {chunk['rerank_score']:.3f}"):
                st.write(chunk["text"][:600])
                st.caption(f"Paper ID: {chunk['paper_id']}  |  Published: {chunk.get('published', 'N/A')[:10]}")

        # log to postgres
        query_log_id = log_query(query, chunks, result["answer"], latency)

        # llm judge
        judge_score = 0
        judge_reasoning = ""
        if run_judge:
            with st.spinner("Running LLM judge evaluation..."):
                judge = llm_judge(query, chunks, result["answer"])
                judge_score = judge["score"]
                judge_reasoning = judge["reasoning"]

            st.subheader("LLM Judge Evaluation")
            color = "score-high" if judge_score >= 4 else "score-mid" if judge_score >= 3 else "score-low"
            st.markdown(f'Score: <span class="{color}">{judge_score}/5</span>', unsafe_allow_html=True)
            st.write(judge_reasoning)

        log_eval_result(
            query_log_id=query_log_id,
            faithfulness=0.0,
            answer_relevancy=0.0,
            context_precision=0.0,
            context_recall=0.0,
            llm_judge_score=judge_score,
            llm_judge_reasoning=judge_reasoning,
        )

        st.success(f"Query #{query_log_id} logged to Postgres")


# ── Tab 2: Metrics Dashboard ──────────────────────────────────────────────────

with tab2:
    st.header("Evaluation Metrics")

    if st.button("Refresh"):
        st.rerun()

    recent = get_recent_queries(limit=100)

    if not recent:
        st.info("No queries logged yet. Run some queries in the Query tab first.")
    else:
        df = pd.DataFrame(recent)

        # top row KPIs
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Queries", len(df))
        with col2:
            avg_latency = df["latency_ms"].mean()
            st.metric("Avg Latency", f"{avg_latency:.0f}ms")
        with col3:
            scored = df[df["llm_judge_score"].notna() & (df["llm_judge_score"] > 0)]
            avg_score = scored["llm_judge_score"].mean() if len(scored) > 0 else 0
            st.metric("Avg Judge Score", f"{avg_score:.2f}/5")
        with col4:
            high_quality = len(scored[scored["llm_judge_score"] >= 4])
            pct = (high_quality / len(scored) * 100) if len(scored) > 0 else 0
            st.metric("Score >= 4", f"{pct:.0f}%")

        st.divider()

        # judge score distribution
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Judge Score Distribution")
            if len(scored) > 0:
                score_counts = scored["llm_judge_score"].value_counts().sort_index()
                fig = px.bar(
                    x=score_counts.index.astype(int),
                    y=score_counts.values,
                    labels={"x": "Score", "y": "Count"},
                    color=score_counts.index.astype(float),
                    color_continuous_scale=["#f44336", "#ff9800", "#ffeb3b", "#8bc34a", "#4caf50"],
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No scored queries yet.")

        with col_right:
            st.subheader("Latency Distribution")
            fig2 = px.histogram(
                df,
                x="latency_ms",
                nbins=20,
                labels={"latency_ms": "Latency (ms)"},
                color_discrete_sequence=["#2196f3"],
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig2, use_container_width=True)

        # trends over time
        trends = get_metric_trends()
        if trends and len(trends) > 1:
            st.subheader("Judge Score Trend")
            trend_df = pd.DataFrame(trends)
            fig3 = px.line(
                trend_df,
                x="date",
                y="avg_judge_score",
                markers=True,
                labels={"avg_judge_score": "Avg Judge Score", "date": "Date"},
                color_discrete_sequence=["#4caf50"],
            )
            fig3.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(range=[0, 5]),
            )
            st.plotly_chart(fig3, use_container_width=True)


# ── Tab 3: Query History ──────────────────────────────────────────────────────

with tab3:
    st.header("Query History")

    if st.button("Refresh History"):
        st.rerun()

    history = get_recent_queries(limit=50)

    if not history:
        st.info("No queries yet.")
    else:
        for row in history:
            score = row.get("llm_judge_score") or 0
            color = "score-high" if score >= 4 else "score-mid" if score >= 3 else "score-low"
            label = f"[#{row['id']}] {row['query'][:80]}  —  Judge: {score}/5  |  {row['latency_ms']}ms"

            with st.expander(label):
                st.write(row["generated_answer"])
                if row.get("created_at"):
                    st.caption(f"Logged at: {row['created_at']}")