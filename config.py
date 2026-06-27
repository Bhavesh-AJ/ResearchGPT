"""Application configuration for ResearchGPT."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os

BASE_DIR        = Path(__file__).resolve().parent
DATA_DIR        = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

@dataclass(frozen=True)
class AppConfig:
    app_name:        str = "ResearchGPT"
    default_model:   str = os.getenv("RESEARCHGPT_MODEL", "gemma4")
    embedding_model: str = os.getenv("RESEARCHGPT_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chunk_size:      int = int(os.getenv("RESEARCHGPT_CHUNK_SIZE",    "1200"))
    chunk_overlap:   int = int(os.getenv("RESEARCHGPT_CHUNK_OVERLAP", "200"))
    retrieval_top_k: int = int(os.getenv("RESEARCHGPT_TOP_K",         "5"))
    max_context_chars: int = int(os.getenv("RESEARCHGPT_MAX_CONTEXT_CHARS", "12000"))
    ollama_host:     str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    request_timeout: int = int(os.getenv("RESEARCHGPT_TIMEOUT", "120"))

CONFIG = AppConfig()

def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
