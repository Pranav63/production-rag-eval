import tiktoken
from dataclasses import dataclass
from loguru import logger

@dataclass
class Chunk:
    text: str
    paper_id: str
    title: str
    chunk_index: int
    token_count: int
    metadata: dict


def get_tokenizer():
    return tiktoken.get_encoding("cl100k_base")


def chunk_paper(
    text: str,
    paper_metadata: dict,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """
    Semantic-aware chunking:
    1. Split on double newlines (paragraph boundaries) first
    2. Then enforce token limits with overlap
    
    This preserves natural paragraph breaks rather than
    cutting mid-sentence like naive fixed-size chunking.
    """
    tokenizer = get_tokenizer()
    
    # split on paragraph boundaries
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
    
    chunks = []
    current_chunk_tokens = []
    current_chunk_text = []
    chunk_index = 0

    for para in paragraphs:
        para_tokens = tokenizer.encode(para)
        
        # if adding this paragraph exceeds chunk_size, flush current chunk
        if len(current_chunk_tokens) + len(para_tokens) > chunk_size and current_chunk_text:
            chunk_text = " ".join(current_chunk_text)
            chunks.append(Chunk(
                text=chunk_text,
                paper_id=paper_metadata["paper_id"],
                title=paper_metadata["title"],
                chunk_index=chunk_index,
                token_count=len(current_chunk_tokens),
                metadata={
                    "authors": paper_metadata["authors"],
                    "published": paper_metadata["published"],
                    "categories": paper_metadata["categories"],
                    "abstract": paper_metadata["abstract"][:300],
                }
            ))
            chunk_index += 1
            
            # overlap: keep last N tokens worth of text
            overlap_tokens = current_chunk_tokens[-overlap:]
            overlap_text = tokenizer.decode(overlap_tokens)
            current_chunk_tokens = overlap_tokens + para_tokens
            current_chunk_text = [overlap_text, para]
        else:
            current_chunk_tokens.extend(para_tokens)
            current_chunk_text.append(para)

    # flush remaining
    if current_chunk_text:
        chunks.append(Chunk(
            text=" ".join(current_chunk_text),
            paper_id=paper_metadata["paper_id"],
            title=paper_metadata["title"],
            chunk_index=chunk_index,
            token_count=len(current_chunk_tokens),
            metadata={
                "authors": paper_metadata["authors"],
                "published": paper_metadata["published"],
                "categories": paper_metadata["categories"],
                "abstract": paper_metadata["abstract"][:300],
            }
        ))

    logger.debug(f"Paper {paper_metadata['paper_id']}: {len(chunks)} chunks")
    return chunks