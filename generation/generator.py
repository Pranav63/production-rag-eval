import os
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

SYSTEM_PROMPT = """You are a research assistant with expertise in machine learning and AI.
Answer questions based strictly on the provided context from research papers.

Rules:
- Only use information present in the provided context
- If the context does not contain enough information, say so explicitly
- Cite the paper titles when referencing specific claims
- Be precise and technical — the audience is ML engineers and researchers
- Do not hallucinate citations or facts not present in the context"""

RAG_PROMPT_TEMPLATE = """Context from research papers:

{context}

---

Question: {question}

Answer based strictly on the context above:"""


def format_context(chunks: list[dict], max_chars_per_chunk: int = 800) -> str:
    """
    Truncate each chunk to max_chars_per_chunk before formatting.
    Full chunks are ~2000 chars each — 5 of them blows the free tier TPM.
    800 chars per chunk keeps total context under 5000 tokens comfortably.
    """
    parts = []
    for i, chunk in enumerate(chunks):
        authors = chunk.get("authors", [])
        author_str = ", ".join(authors[:2])
        if len(authors) > 2:
            author_str += " et al."

        # truncate the text
        text = chunk['text'][:max_chars_per_chunk]
        if len(chunk['text']) > max_chars_per_chunk:
            text += "..."

        parts.append(
            f"[{i+1}] From: \"{chunk['title']}\"\n"
            f"Authors: {author_str}\n"
            f"---\n{text}"
        )
    return "\n\n".join(parts)
def generate_groq(question: str, chunks: list[dict]) -> dict:
    from groq import Groq

    client = Groq(api_key=GROQ_API_KEY)
    context = format_context(chunks, max_chars_per_chunk=800)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",  # higher free tier limits than llama-3.1-8b-instant
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=256,
    )

    answer = response.choices[0].message.content
    usage = response.usage

    logger.info(
        f"Groq generation complete. "
        f"Tokens: {usage.prompt_tokens} in / {usage.completion_tokens} out"
    )

    return {
        "answer": answer,
        "model": "llama3-8b-8192",
        "provider": "groq",
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
    }

def generate_ollama(question: str, chunks: list[dict]) -> dict:
    import httpx

    context = format_context(chunks)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    response = httpx.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": 0.1},
            "stream": False,
        },
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json()
    answer = data["message"]["content"]

    logger.info(f"Ollama generation complete. Model: {OLLAMA_MODEL}")

    return {
        "answer": answer,
        "model": OLLAMA_MODEL,
        "provider": "ollama",
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }


def generate(question: str, chunks: list[dict]) -> dict:
    """
    Main entry point. Routes to Groq or Ollama based on LLM_PROVIDER env var.
    Same Llama 3.1 8B model either way — consistent behavior across environments.
    """
    if not chunks:
        return {
            "answer": "No relevant context found in the knowledge base for this question.",
            "model": None,
            "provider": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    if LLM_PROVIDER == "groq":
        return generate_groq(question, chunks)
    elif LLM_PROVIDER == "ollama":
        return generate_ollama(question, chunks)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}. Use 'groq' or 'ollama'")