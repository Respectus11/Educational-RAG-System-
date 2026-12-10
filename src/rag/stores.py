"""Persistent local stores for Dense Vectors (NumPy) and Sparse BM25."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from rag.models import Chunk, ScoredChunk

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving underscores (e.g., err_code)."""
    return TOKEN_PATTERN.findall(text.lower())


class VectorStore:
    """In-memory & disk-persisted dense vector store using cosine similarity."""

    def __init__(self, chunks: list[Chunk] | None = None, embeddings: np.ndarray | None = None) -> None:
        self.chunks: list[Chunk] = chunks or []
        self.embeddings: np.ndarray = (
            embeddings if embeddings is not None else np.empty((0, 0), dtype=np.float32)
        )

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Replace or set the indexed chunks and their L2-normalized embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embedding rows")
        self.chunks = list(chunks)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[ScoredChunk]:
        """Return top_k chunks ranked by cosine similarity (dot product on unit vectors)."""
        if not self.chunks or self.embeddings.size == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        scores = self.embeddings @ q
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            ScoredChunk(chunk=self.chunks[int(idx)], score=float(scores[int(idx)]), rank=rank)
            for rank, idx in enumerate(top_indices, start=1)
        ]

    def save(self, index_dir: Path | str) -> None:
        """Persist chunks metadata as JSON and vectors as compressed .npz."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        chunks_payload = [asdict(c) for c in self.chunks]
        (out_dir / "chunks.json").write_text(json.dumps(chunks_payload, indent=2), encoding="utf-8")
        np.savez_compressed(out_dir / "vectors.npz", embeddings=self.embeddings)

    @classmethod
    def load(cls, index_dir: Path | str) -> "VectorStore":
        """Load chunks and vectors from disk."""
        in_dir = Path(index_dir)
        chunks_path = in_dir / "chunks.json"
        vectors_path = in_dir / "vectors.npz"
        if not chunks_path.exists() or not vectors_path.exists():
            raise FileNotFoundError(
                f"Index not found in '{in_dir}'. Run `python -m rag.cli ingest` first."
            )

        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in raw_chunks]
        with np.load(vectors_path) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        return cls(chunks=chunks, embeddings=embeddings)


class BM25Store:
    """Sparse lexical index built with BM25Okapi over tokenized chunks."""

    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self.chunks: list[Chunk] = chunks or []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        if self.chunks:
            self.build(self.chunks)

    def build(self, chunks: list[Chunk]) -> None:
        """Tokenize chunks and construct the BM25Okapi index."""
        self.chunks = list(chunks)
        self._corpus_tokens = [tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens) if self.chunks else None

    def search(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        """Return top_k chunks with positive BM25 scores."""
        if not self.chunks or self._bm25 is None:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1]

        results: list[ScoredChunk] = []
        for idx in top_indices:
            score = float(scores[int(idx)])
            if score <= 0.0:
                break
            results.append(
                ScoredChunk(chunk=self.chunks[int(idx)], score=score, rank=len(results) + 1)
            )
            if len(results) >= top_k:
                break
        return results
