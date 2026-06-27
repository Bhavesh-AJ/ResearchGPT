"""Research gap and future-work detection."""
from __future__ import annotations
from langchain_core.prompts import PromptTemplate
from config import CONFIG
from modules.ollama_client import generate_with_ollama
from modules.pdf_processor import PageText, combine_pages

GAP_PROMPT = PromptTemplate.from_template(
"""Analyze the research paper below for gaps and opportunities.

Paper text:
{paper_text}

Return clearly numbered sections:
1. **Stated Limitations** (from the paper itself, cite pages)
2. **Implicit Gaps** (limitations the authors didn't acknowledge)
3. **Future Work Suggested** (by the authors)
4. **Open Research Problems** (broader field-level gaps)
5. **M.Tech / MCA Extension Ideas** (practical project ideas building on this paper)
"""
)

def detect_research_gaps(pages: list[PageText], model: str = CONFIG.default_model) -> str:
    text   = combine_pages(pages, max_chars=CONFIG.max_context_chars)
    prompt = GAP_PROMPT.format(paper_text=text)
    return generate_with_ollama(prompt, model=model)
