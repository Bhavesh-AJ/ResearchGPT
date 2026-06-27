"""FAISS vector store with cosine-similarity search and local persistence."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import logging
import pickle
import faiss
import numpy as np
from config import VECTORSTORE_DIR
from modules.chunking import DocumentChunk

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float

class FaissVectorStore:
    def __init__(self, index: faiss.Index | None = None, chunks: list[DocumentChunk] | None = None) -> None:
        self.index  = index
        self.chunks = chunks or []

    @property
    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    @classmethod
    def from_embeddings(cls, chunks: list[DocumentChunk], embeddings: np.ndarray) -> "FaissVectorStore":
        if not chunks:
            raise ValueError("Cannot build a vector store without chunks.")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError("Embeddings shape mismatch.")
        dimension = embeddings.shape[1]
        # Normalise before indexing so IndexFlatIP == cosine similarity
        normed = embeddings.astype("float32").copy()
        faiss.normalize_L2(normed)
        index = faiss.IndexFlatIP(dimension)
        index.add(normed)
        return cls(index=index, chunks=chunks)

    def save(self, directory: Path = VECTORSTORE_DIR, name: str = "researchgpt") -> None:
        if self.index is None:
            raise ValueError("No index to save.")
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / f"{name}.faiss"))
        with (directory / f"{name}_chunks.pkl").open("wb") as fh:
            pickle.dump(self.chunks, fh)
        logger.info("Saved FAISS index with %d chunks.", len(self.chunks))

    @classmethod
    def load(cls, directory: Path = VECTORSTORE_DIR, name: str = "researchgpt") -> "FaissVectorStore":
        ip = directory / f"{name}.faiss"
        cp = directory / f"{name}_chunks.pkl"
        if not ip.exists() or not cp.exists():
            raise FileNotFoundError("No saved vector store found.")
        index = faiss.read_index(str(ip))
        with cp.open("rb") as fh:
            chunks = pickle.load(fh)
        return cls(index=index, chunks=chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self.index is None:
            raise ValueError("Index not loaded.")
        q = query_embedding.reshape(1, -1).astype("float32")
        faiss.normalize_L2(q)
        top_k   = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q, top_k)
        return [
            SearchResult(chunk=self.chunks[int(i)], score=float(s))
            for s, i in zip(scores[0], indices[0]) if i >= 0
        ]
