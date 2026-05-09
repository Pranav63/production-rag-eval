import arxiv
import fitz  # PyMuPDF
import os
import json
from pathlib import Path
from loguru import logger
from tqdm import tqdm

PAPERS_DIR = Path("data/papers")
METADATA_FILE = Path("data/metadata.json")

SEARCH_QUERIES = [
    "retrieval augmented generation evaluation",
    "LLM evaluation faithfulness",
    "RAG benchmark",
    "large language model hallucination detection",
    "dense retrieval semantic search",
]

def download_papers(max_results_per_query: int = 20) -> list[dict]:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    
    client = arxiv.Client()
    all_metadata = []
    seen_ids = set()

    for query in SEARCH_QUERIES:
        logger.info(f"Searching arxiv: '{query}'")
        search = arxiv.Search(
            query=query,
            max_results=max_results_per_query,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        for paper in tqdm(client.results(search), desc=query):
            paper_id = paper.entry_id.split("/")[-1]
            if paper_id in seen_ids:
                continue
            seen_ids.add(paper_id)

            pdf_path = PAPERS_DIR / f"{paper_id}.pdf"
            if not pdf_path.exists():
                try:
                    paper.download_pdf(dirpath=str(PAPERS_DIR), filename=f"{paper_id}.pdf")
                except Exception as e:
                    logger.warning(f"Failed to download {paper_id}: {e}")
                    continue

            all_metadata.append({
                "paper_id": paper_id,
                "title": paper.title,
                "authors": [a.name for a in paper.authors],
                "abstract": paper.summary,
                "published": paper.published.isoformat(),
                "categories": paper.categories,
                "pdf_path": str(pdf_path),
            })

    # save metadata
    METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(METADATA_FILE, "w") as f:
        json.dump(all_metadata, f, indent=2)

    logger.info(f"Downloaded {len(all_metadata)} papers")
    return all_metadata


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract clean text from PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    # basic cleanup
    text = "\n".join(
        line.strip() for line in text.splitlines() if len(line.strip()) > 20
    )
    return text


if __name__ == "__main__":
    papers = download_papers(max_results_per_query=15)
    logger.info(f"Total papers: {len(papers)}")
    
    # test extraction on first paper
    if papers:
        text = extract_text_from_pdf(papers[0]["pdf_path"])
        logger.info(f"Sample text (first 500 chars):\n{text[:500]}")