"""Unit tests for VectorStore, BM25Store, and Reciprocal Rank Fusion."""

from pathlib import Path
import numpy as np
import pytest

from rag.models import Chunk, ScoredChunk
from rag.retrieval import reciprocal_rank_fusion
from rag.stores import BM25Store, VectorStore


def _make_chunk(cid: str, text: str) -> Chunk:
    source, idx = cid.split("#")
    return Chunk(chunk_id=cid, text=text, source=source, chunk_index=int(idx))


def test_vector_store_search_and_persistence(tmp_path: Path):
    chunks = [
        _make_chunk("doc.md#0", "alpha"),
        _make_chunk("doc.md#1", "beta"),
    ]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    store = VectorStore()
    store.add(chunks, embeddings)
    store.save(tmp_path)

    loaded = VectorStore.load(tmp_path)
    results = loaded.search(np.array([0.9, 0.1], dtype=np.float32), top_k=2)
    assert [r.chunk.chunk_id for r in results] == ["doc.md#0", "doc.md#1"]
    assert results[0].score > results[1].score


def test_bm25_store_exact_keyword_match():
    chunks = [
        _make_chunk("a.md#0", "Dense embeddings capture semantic meaning."),
        _make_chunk("b.md#0", "Error ERR_CONNECTION_REFUSED occurs on port 11434."),
        _make_chunk("c.md#0", "Cross-encoders score query and passage jointly."),
    ]
    bm25 = BM25Store(chunks)
    results = bm25.search("ERR_CONNECTION_REFUSED", top_k=2)
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "b.md#0"


def test_reciprocal_rank_fusion_math():
    c1 = _make_chunk("doc.md#0", "first")
    c2 = _make_chunk("doc.md#1", "second")
    c3 = _make_chunk("doc.md#2", "third")

    dense = [
        ScoredChunk(chunk=c1, score=0.9, rank=1),
        ScoredChunk(chunk=c2, score=0.8, rank=2),
    ]
    sparse = [
        ScoredChunk(chunk=c2, score=12.0, rank=1),
        ScoredChunk(chunk=c3, score=9.0, rank=2),
    ]

    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_k=3)
    # c2 appears at rank 2 in dense and rank 1 in sparse -> highest RRF score
    assert fused[0].chunk.chunk_id == "doc.md#1"
    expected_c2 = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
    assert fused[0].score == pytest.approx(expected_c2)
