"""Research paper summarisation agent."""
from __future__ import annotations
from langchain_core.prompts import PromptTemplate
from config import CONFIG
from modules.ollama_client import generate_with_ollama
from modules.pdf_processor import PageText, combine_pages

SUMMARY_PROMPT = PromptTemplate.from_template(
"""You are a research paper summariser for postgraduate students.
Produce a concise, evidence-grounded structured summary.

Paper text:
{paper_text}

Return these sections with clear headings:
1. Abstract Summary
2. Objective / Research Question
3. Methodology
4. Key Results & Findings
5. Conclusion
6. Key Contributions

Cite page numbers wherever possible as [p.N].
"""
)

def summarize_paper(pages: list[PageText], model: str = CONFIG.default_model) -> str:
    text   = combine_pages(pages, max_chars=CONFIG.max_context_chars)
    prompt = SUMMARY_PROMPT.format(paper_text=text)
    return generate_with_ollama(prompt, model=model)
