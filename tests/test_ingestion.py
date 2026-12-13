"""Unit tests for document loading and recursive chunking."""

from pathlib import Path
import pytest

from rag.ingestion import chunk_documents, load_documents, split_text_recursive
from rag.models import Document


def test_split_text_recursive_preserves_short_text():
    text = "Short paragraph."
    assert split_text_recursive(text, chunk_size=100, chunk_overlap=20) == ["Short paragraph."]


def test_split_text_recursive_respects_size_and_overlap():
    text = (
        "First sentence about dense retrieval.\n\n"
        "Second sentence about sparse BM25 retrieval.\n\n"
        "Third sentence about reciprocal rank fusion and reranking."
    )
    chunks = split_text_recursive(text, chunk_size=75, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(len(c) <= 75 for c in chunks)


def test_split_text_recursive_validates_args():
    with pytest.raises(ValueError):
        split_text_recursive("abc", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        split_text_recursive("abc", chunk_size=50, chunk_overlap=50)


def test_load_and_chunk_documents(tmp_path: Path):
    (tmp_path / "a.md").write_text("# Title\n\nSome content here.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Plain text file.", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")

    docs = load_documents(tmp_path)
    assert [d.source for d in docs] == ["a.md", "b.txt"]

    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=10)
    assert chunks[0].chunk_id == "a.md#0"
    assert chunks[1].chunk_id == "b.txt#0"
    assert chunks[0].citation == "a.md#0"
