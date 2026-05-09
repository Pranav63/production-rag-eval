import os
from loguru import logger
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
JUDGE_MODEL = "llama-3.3-70b-versatile"

JUDGE_PROMPT = """You are an expert evaluator of AI-generated answers from RAG systems.

Given a question, the context retrieved from a knowledge base, and the generated answer,
score the answer on a scale of 1 to 5.

Scoring criteria:
1 - Answer is wrong, hallucinated, or completely unsupported by context
2 - Answer is partially correct but contains unsupported claims
3 - Answer is mostly correct but misses key information from context
4 - Answer is correct and well-supported by context, minor gaps
5 - Answer is accurate, complete, well-cited, and fully grounded in context

Question: {question}

Retrieved Context:
{context}

Generated Answer:
{answer}

Respond in this exact format:
SCORE: <1-5>
REASONING: <one paragraph explaining the score>"""


def llm_judge(
    question: str,
    context_chunks: list[dict],
    answer: str,
) -> dict:
    """
    LLM-as-judge evaluation.
    Uses a stronger prompt with explicit rubric to get consistent scores.
    Separate from RAGAS — provides human-interpretable reasoning.
    """
    client = Groq(api_key=GROQ_API_KEY)

    context_text = "\n\n".join([
        f"[{i+1}] {c['text'][:300]}"
        for i, c in enumerate(context_chunks)
    ])

    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context_text,
        answer=answer,
    )

    try:
        response = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,  # deterministic scoring
            max_tokens=256,
        )

        raw = response.choices[0].message.content.strip()
        score, reasoning = parse_judge_response(raw)

        logger.info(f"LLM judge score: {score}/5")
        return {"score": score, "reasoning": reasoning, "raw": raw}

    except Exception as e:
        logger.error(f"LLM judge failed: {e}")
        return {"score": 0, "reasoning": f"Evaluation failed: {e}", "raw": ""}


def parse_judge_response(raw: str) -> tuple[int, str]:
    """Parse SCORE and REASONING from judge response."""
    score = 0
    reasoning = ""

    for line in raw.split("\n"):
        if line.startswith("SCORE:"):
            try:
                score = int(line.replace("SCORE:", "").strip())
            except ValueError:
                score = 0
        elif line.startswith("REASONING:"):
            reasoning = line.replace("REASONING:", "").strip()

    return score, reasoning