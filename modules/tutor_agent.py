"""Tutor agent — explains concepts from paper context."""
from __future__ import annotations
from langchain_core.prompts import PromptTemplate
from config import CONFIG
from modules.embeddings import embed_texts
from modules.ollama_client import generate_with_ollama
from modules.rag_engine import format_context
from modules.vector_store import FaissVectorStore

PERSONAS = {
    "Beginner": "You are tutoring a first-year student. Use simple language, real-world analogies, and avoid jargon. Break down every concept step by step.",
    "Expert":   "You are tutoring a PhD researcher. Use precise technical language, reference methodology details, and include formal definitions.",
}

TUTOR_PROMPT = PromptTemplate.from_template(
"""{persona}

The student wants to understand this concept from the paper:
{question}

Relevant paper context:
{context}

Include page references [p.N] for every key point.
"""
)

def explain_concept(
    vector_store: FaissVectorStore,
    question: str,
    mode: str = "Beginner",
    model: str = CONFIG.default_model,
) -> str:
    query_emb = embed_texts([question])
    results   = vector_store.search(query_emb, top_k=CONFIG.retrieval_top_k)
    persona   = PERSONAS.get(mode, PERSONAS["Beginner"])
    prompt    = TUTOR_PROMPT.format(
        persona  = persona,
        question = question,
        context  = format_context(results),
    )
    return generate_with_ollama(prompt, model=model)
