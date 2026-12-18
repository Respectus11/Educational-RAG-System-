"""Unit and integration tests for AI Agent Mode (tools, memory, ReAct loop, offline fallback)."""

from pathlib import Path
import json
import numpy as np
import pytest

from rag.agent import AgentMemory, RAGAgent
from rag.config import RAGConfig
from rag.llm import OllamaClient
from rag.models import ScoredChunk
from rag.pipeline import RAGPipeline
from rag.tools import ToolRegistry, safe_calculate


class _StubEmbedder:
    KEYWORDS = ["rrf", "bm25", "rerank", "chunk", "rag"]

    def _encode_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.array([float(lower.count(kw)) for kw in self.KEYWORDS], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else np.ones(len(self.KEYWORDS), dtype=np.float32) / np.sqrt(len(self.KEYWORDS))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class _StubReranker:
    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int = 4) -> list[ScoredChunk]:
        q_words = set(query.lower().split())
        scored = [(c, float(len(q_words & set(c.chunk.text.lower().split())))) for c in candidates]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            ScoredChunk(chunk=c.chunk, score=s, rank=rank, previous_rank=c.rank)
            for rank, (c, s) in enumerate(scored[:top_n], start=1)
        ]


class _MockLLM:
    """Scripted LLM backend returning JSON ReAct steps."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0

    def chat(self, messages: list[dict[str, str]]) -> tuple[str, str]:
        self.calls += 1
        if not self._replies:
            return "", ""
        return self._replies.pop(0), "ollama"


def _build_test_pipeline(tmp_path: Path) -> RAGPipeline:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "fusion.md").write_text(
        "Reciprocal Rank Fusion (RRF) combines dense and BM25 rankings using 1 / (k + rank).",
        encoding="utf-8",
    )
    (docs_dir / "chunking.md").write_text(
        "Recursive chunking uses chunk overlap to avoid severing sentences.",
        encoding="utf-8",
    )
    config = RAGConfig(
        index_dir=tmp_path / "index",
        docs_dir=docs_dir,
        notes_dir=tmp_path / "notes",
        ollama_base_url="http://127.0.0.1:59999",
        llm_api_key_env="__TEST_DISABLED_API_KEY__",
    )
    pipeline = RAGPipeline(
        config=config,
        embedder=_StubEmbedder(),
        reranker=_StubReranker(),
        llm_client=OllamaClient(
            base_url=config.ollama_base_url,
            timeout_s=0.1,
            api_key_env="__TEST_DISABLED_API_KEY__",
        ),
    )
    pipeline.ingest(docs_dir)
    return pipeline


def test_safe_calculate_valid_and_blocked():
    assert pytest.approx(safe_calculate("1 / (60 + 1)"), rel=1e-5) == 1 / 61
    assert safe_calculate("round(sqrt(16) + 2 * 3, 2)") == 10.0

    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        safe_calculate("1 / 0")


def test_tool_registry_operations_and_path_safety(tmp_path: Path):
    pipeline = _build_test_pipeline(tmp_path)
    registry = ToolRegistry(pipeline)

    docs_res = registry.execute("list_documents")
    assert "fusion.md" in docs_res.output
    assert "chunking.md" in docs_res.output

    search_res = registry.execute("search_knowledge_base", {"query": "How does RRF work?", "top_n": 2})
    assert "fusion.md#0" in search_res.citations

    note_res = registry.execute("save_note", {"filename": "../evil_escape.md", "content": "Safe note"})
    assert "Saved note" in note_res.output
    assert (pipeline.config.notes_dir / "evil_escape.md").exists()
    assert not (tmp_path / "evil_escape.md").exists()


def test_react_agent_with_mocked_llm(tmp_path: Path):
    pipeline = _build_test_pipeline(tmp_path)
    mock_llm = _MockLLM(
        [
            json.dumps(
                {
                    "thought": "Search the knowledge base for RRF.",
                    "action": {"name": "search_knowledge_base", "arguments": {"query": "RRF formula", "top_n": 1}},
                }
            ),
            json.dumps(
                {
                    "thought": "Compute 1/(60+1) to verify the rank 1 score.",
                    "action": {"name": "calculate", "arguments": {"expression": "1 / (60 + 1)"}},
                }
            ),
            json.dumps(
                {
                    "thought": "I have both the citation and the computed score.",
                    "final_answer": "RRF uses 1 / (k + rank) [fusion.md#0], which equals 0.016393 for rank 1, k=60.",
                }
            ),
        ]
    )
    agent = RAGAgent(pipeline=pipeline, llm=mock_llm)
    turn = agent.run("Explain RRF and compute rank 1 for k=60")

    assert turn.mode == "ollama"
    assert len(turn.steps) == 3
    assert turn.steps[0].action is not None and turn.steps[0].action.name == "search_knowledge_base"
    assert turn.steps[1].action is not None and turn.steps[1].action.name == "calculate"
    assert "fusion.md#0" in turn.citations
    assert len(agent.memory.turns) == 1


def test_offline_agent_multiturn_memory_and_note_saving(tmp_path: Path):
    pipeline = _build_test_pipeline(tmp_path)
    agent = RAGAgent(pipeline=pipeline)  # unreachable port triggers offline agent fallback

    turn1 = agent.run("What documents are in the knowledge base, and how does RRF work?")
    assert turn1.mode == "offline"
    assert "fusion.md#0" in turn1.citations
    assert any(s.action and s.action.name == "list_documents" for s in turn1.steps)
    assert any(s.action and s.action.name == "search_knowledge_base" for s in turn1.steps)

    turn2 = agent.run("Calculate the RRF score for rank 1 with k=60")
    assert any(s.action and s.action.name == "calculate" for s in turn2.steps)
    assert "0.016393" in turn2.final_answer

    turn3 = agent.run("Save a summary of what we discussed to rrf_summary.md")
    assert any(s.action and s.action.name == "save_note" for s in turn3.steps)
    saved_file = pipeline.config.notes_dir / "rrf_summary.md"
    assert saved_file.exists()
    assert "0.016393" in saved_file.read_text(encoding="utf-8")
    assert len(agent.memory.turns) == 3
    assert "Turn 1 User:" in agent.memory.format_context()
