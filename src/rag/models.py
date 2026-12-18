"""Explicit data models for every stage of the RAG pipeline."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """A raw loaded source document before chunking."""

    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    """A single indexed text chunk with traceable source metadata."""

    chunk_id: str
    text: str
    source: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Return canonical citation tag such as 'rag_architecture.md#0'."""
        return f"{self.source}#{self.chunk_index}"


@dataclass(slots=True)
class ScoredChunk:
    """A chunk paired with a retrieval/fusion/rerank score and rank."""

    chunk: Chunk
    score: float
    rank: int
    previous_rank: int | None = None


@dataclass(slots=True)
class RetrievalTrace:
    """Full intermediate trace across Dense, BM25, RRF, and Cross-Encoder stages."""

    query: str
    dense_results: list[ScoredChunk]
    sparse_results: list[ScoredChunk]
    rrf_results: list[ScoredChunk]
    reranked_results: list[ScoredChunk]


@dataclass(slots=True)
class RAGResponse:
    """Final response returned by RAGPipeline.query()."""

    query: str
    answer: str
    prompt: str
    used_ollama: bool
    citations: list[str]
    trace: RetrievalTrace


@dataclass(slots=True)
class ToolCall:
    """A single tool invocation chosen by the AI agent."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AgentStep:
    """One Reason -> Act -> Observe step in the agent loop."""

    step_number: int
    thought: str
    action: ToolCall | None = None
    observation: str = ""


@dataclass(slots=True)
class AgentTurn:
    """Complete record of one user request handled by the AI agent."""

    user_input: str
    steps: list[AgentStep]
    final_answer: str
    citations: list[str]
    mode: str  # "ollama", "api", or "offline"
