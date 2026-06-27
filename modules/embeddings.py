"""Sentence Transformer embedding pipeline."""
from __future__ import annotations
from functools import lru_cache
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from config import CONFIG
from modules.chunking import DocumentChunk

logger = logging.getLogger(__name__)

@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = CONFIG.embedding_model) -> SentenceTransformer:
    logger.info("Loading embedding model: %s", model_name)
    return SentenceTransformer(model_name)

def embed_texts(texts: list[str], model_name: str = CONFIG.embedding_model) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype="float32")
    model = get_embedding_model(model_name)
    vecs  = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")

def embed_chunks(chunks: list[DocumentChunk], model_name: str = CONFIG.embedding_model) -> np.ndarray:
    return embed_texts([c.text for c in chunks], model_name=model_name)
