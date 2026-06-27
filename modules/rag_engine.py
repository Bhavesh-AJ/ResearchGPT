"""RAG orchestration for citation-aware question answering."""
from __future__ import annotations
from dataclasses import dataclass
from langchain_core.prompts import PromptTemplate
from config import CONFIG
from modules.embeddings import embed_texts
from modules.ollama_client import generate_with_ollama
from modules.vector_store import FaissVectorStore, SearchResult

RAG_PROMPT = PromptTemplate.from_template(
"""You are ResearchGPT, a precise research-paper assistant.
Answer ONLY using the retrieved context below. If the answer is not found in the context, respond:
"The uploaded paper does not contain enough evidence to answer this question."

Question:
{question}

Retrieved context:
{context}

Format your answer as:
**Direct Answer**
<your answer>

**Evidence**
<cite as [SourceName, p.PAGE] for every claim>

**Caveats** (if any)
<limitations or uncertainties>
"""
)

@dataclass(frozen=True)
class RagAnswer:
    answer:  str
    sources: list[SearchResult]

def format_context(results: list[SearchResult], max_chars: int = CONFIG.max_context_chars) -> str:
    parts, total = [], 0
    for r in results:
        c      = r.chunk
        header = f"[{c.source_id}, p.{c.page_number}, chunk {c.chunk_index}, score {r.score:.3f}]"
        block  = f"{header}\n{c.text}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)

class RagEngine:
    def __init__(self, vector_store: FaissVectorStore, model: str = CONFIG.default_model) -> None:
        self.vector_store = vector_store
        self.model        = model

    def answer(self, question: str, top_k: int = CONFIG.retrieval_top_k) -> RagAnswer:
        query_emb = embed_texts([question])
        results   = self.vector_store.search(query_emb, top_k=top_k)
        context   = format_context(results)
        prompt    = RAG_PROMPT.format(question=question, context=context)
        text      = generate_with_ollama(prompt, model=self.model)
        return RagAnswer(answer=text, sources=results)
