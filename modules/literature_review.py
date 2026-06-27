"""Multi-paper comparative literature review generator."""
from __future__ import annotations
from collections import defaultdict
from langchain_core.prompts import PromptTemplate
from config import CONFIG
from modules.ollama_client import generate_with_ollama
from modules.pdf_processor import PageText

LIT_REVIEW_PROMPT = PromptTemplate.from_template(
"""You are writing an academic literature review from multiple research papers.

Paper excerpts:
{papers}

Return clearly headed sections:
1. **Comparative Overview** — what each paper addresses
2. **Similarities** — shared methods, findings, or themes
3. **Key Differences** — contradictions or diverging approaches
4. **Research Trends** — patterns across the papers
5. **Consolidated Gaps** — gaps common to all papers
6. **Recommended Research Direction** — what should be done next

Use [SourceName, p.N] citations throughout.
"""
)

def generate_literature_review(pages: list[PageText], model: str = CONFIG.default_model) -> str:
    grouped: dict[str, list[PageText]] = defaultdict(list)
    for page in pages:
        grouped[page.source_id].append(page)

    per_paper_budget = max(2500, CONFIG.max_context_chars // max(1, len(grouped)))
    sections: list[str] = []
    for source_id, source_pages in grouped.items():
        text = "\n\n".join(
            f"[{source_id}, p.{p.page_number}]\n{p.text}" for p in source_pages
        )[:per_paper_budget]
        sections.append(f"### {source_id}\n{text}")

    combined = "\n\n".join(sections)
    return generate_with_ollama(LIT_REVIEW_PROMPT.format(papers=combined), model=model)
