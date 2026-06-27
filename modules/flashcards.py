"""Flashcard generation and CSV export."""
from __future__ import annotations
import csv
import io
from dataclasses import dataclass
from langchain_core.prompts import PromptTemplate
from config import CONFIG
from modules.ollama_client import generate_with_ollama
from modules.pdf_processor import PageText, combine_pages

FLASHCARD_PROMPT = PromptTemplate.from_template(
"""Create 15 question-answer flashcards from the research paper below.

Paper text:
{paper_text}

Return ONLY a CSV with exactly these columns (no markdown fences, no extra text):
question,answer,page_reference

Example row:
What is the main contribution?,A novel attention mechanism for document retrieval.,p.3
"""
)

@dataclass
class Flashcard:
    question:       str
    answer:         str
    page_reference: str

def generate_flashcards(pages: list[PageText], model: str = CONFIG.default_model) -> str:
    text   = combine_pages(pages, max_chars=CONFIG.max_context_chars)
    prompt = FLASHCARD_PROMPT.format(paper_text=text)
    return generate_with_ollama(prompt, model=model)

def parse_flashcards(raw_csv: str) -> list[Flashcard]:
    """Parse LLM CSV output into Flashcard objects, skipping malformed rows."""
    lines = [l.strip() for l in raw_csv.splitlines() if l.strip()]
    # Find the header row
    start = next(
        (i for i, l in enumerate(lines) if "question" in l.lower() and "answer" in l.lower()),
        0,
    )
    cleaned = "\n".join(lines[start:])
    cards: list[Flashcard] = []
    try:
        reader = csv.DictReader(io.StringIO(cleaned))
        for row in reader:
            q = row.get("question", "").strip()
            a = row.get("answer", "").strip()
            p = row.get("page_reference", "").strip()
            if q and a:
                cards.append(Flashcard(question=q, answer=a, page_reference=p))
    except Exception:
        pass
    return cards

def normalize_flashcard_csv(raw_csv: str) -> str:
    cards = parse_flashcards(raw_csv)
    if not cards:
        return raw_csv
    out = io.StringIO()
    w   = csv.writer(out)
    w.writerow(["question", "answer", "page_reference"])
    for c in cards:
        w.writerow([c.question, c.answer, c.page_reference])
    return out.getvalue()
