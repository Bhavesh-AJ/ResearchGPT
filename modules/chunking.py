"""Document chunking utilities."""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
from modules.pdf_processor import PageText

@dataclass(frozen=True)
class DocumentChunk:
    chunk_id:    str
    text:        str
    source_id:   str
    page_number: int
    chunk_index: int
    metadata:    dict = field(default_factory=dict)

def _make_chunk_id(source_id: str, page_number: int, chunk_index: int, text: str) -> str:
    raw = f"{source_id}:{page_number}:{chunk_index}:{text}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]

def split_pages_into_chunks(
    pages: list[PageText],
    chunk_size: int  = 1200,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    chunks: list[DocumentChunk] = []
    for page in pages:
        text = page.text
        start, local_idx = 0, 0
        while start < len(text):
            end        = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                cid = _make_chunk_id(page.source_id, page.page_number, local_idx, chunk_text)
                chunks.append(DocumentChunk(
                    chunk_id    = cid,
                    text        = chunk_text,
                    source_id   = page.source_id,
                    page_number = page.page_number,
                    chunk_index = local_idx,
                    metadata    = {
                        "source_id":   page.source_id,
                        "page_number": page.page_number,
                        "chunk_index": local_idx,
                    },
                ))
            if end == len(text):
                break
            start     = max(end - chunk_overlap, start + 1)
            local_idx += 1
    return chunks
