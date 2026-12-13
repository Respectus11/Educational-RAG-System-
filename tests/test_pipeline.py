"""End-to-end pipeline test with deterministic stub embedder/reranker and offline fallback."""

from pathlib import Path
import numpy as np

from rag.config import RAGConfig
from rag.llm import OllamaClient
from rag.models import ScoredChunk
from rag.pipeline import RAGPipeline


class StubEmbedder:
    """Bag-of-keywords deterministic embedder for fast offline testing."""

    KEYWORDS = ["rrf", "bm25", "rerank", "chunk", "ollama"]

    def _encode_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.array([float(lower.count(kw)) for kw in self.KEYWORDS], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else np.ones(len(self.KEYWORDS), dtype=np.float32) / np.sqrt(len(self.KEYWORDS))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class StubReranker:
    """Deterministic reranker scoring by keyword overlap with query."""

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int = 4) -> list[ScoredChunk]:
        q_words = set(query.lower().split())
        scored = [
            (c, float(len(q_words & set(c.chunk.text.lower().split()))))
            for c in candidates
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            ScoredChunk(chunk=c.chunk, score=s, rank=rank, previous_rank=c.rank)
            for rank, (c, s) in enumerate(scored[:top_n], start=1)
        ]


def test_end_to_end_pipeline_with_offline_fallback(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "fusion.md").write_text(
        "Reciprocal Rank Fusion (RRF) combines dense and BM25 rankings using 1 / (k + rank).",
        encoding="utf-8",
    )
    (docs_dir / "other.md").write_text(
        "Chunk overlap prevents sentences from being cut in half during ingestion.",
        encoding="utf-8",
    )

    config = RAGConfig(index_dir=tmp_path / "index", ollama_base_url="http://127.0.0.1:59999")
    pipeline = RAGPipeline(
        config=config,
        embedder=StubEmbedder(),
        reranker=StubReranker(),
        llm_client=OllamaClient(base_url=config.ollama_base_url, timeout_s=0.2),
    )

    num_chunks = pipeline.ingest(docs_dir)
    assert num_chunks == 2

    response = pipeline.query("How does RRF combine dense and BM25?")
    assert response.used_ollama is False
    assert "fusion.md#0" in response.citations
    assert "RRF" in response.answer or "Reciprocal Rank Fusion" in response.answer
    assert len(response.trace.rrf_results) >= 1
    assert len(response.trace.reranked_results) >= 1
