"""Local dense embedding wrapper using sentence-transformers."""

from typing import Protocol
import numpy as np


class Embedder(Protocol):
    """Protocol for dense text embedders (allows clean mocking in unit tests)."""

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, query: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Lazy-loaded bi-encoder producing L2-normalized float32 embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of document chunks into unit-normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D unit-normalized float32 vector."""
        vectors = self.embed_documents([query])
        return vectors[0]
