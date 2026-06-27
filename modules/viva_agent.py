"""Viva question generator agent."""
from __future__ import annotations
from langchain_core.prompts import PromptTemplate
from config import CONFIG
from modules.ollama_client import generate_with_ollama
from modules.pdf_processor import PageText, combine_pages

VIVA_PROMPT = PromptTemplate.from_template(
"""Generate a comprehensive viva preparation set for this research paper.

Paper text:
{paper_text}

Return exactly:

## Basic Questions (5)
For each: Q: <question> | A: <model answer with page ref>

## Intermediate Questions (5)
For each: Q: <question> | A: <model answer with page ref>

## Advanced / Critical Questions (5)
For each: Q: <question> | A: <model answer with page ref>

Keep answers accurate and cite page numbers as [p.N] where possible.
"""
)

def generate_viva_questions(pages: list[PageText], model: str = CONFIG.default_model) -> str:
    text   = combine_pages(pages, max_chars=CONFIG.max_context_chars)
    prompt = VIVA_PROMPT.format(paper_text=text)
    return generate_with_ollama(prompt, model=model)
