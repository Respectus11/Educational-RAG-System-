"""Central configuration for the medium-level RAG pipeline."""

from dataclasses import dataclass, field
import os
from pathlib import Path


def _load_dotenv() -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"):
        if not candidate.is_file():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
        break


_load_dotenv()


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, "").strip() or default


@dataclass(slots=True)
class RAGConfig:
    """Configuration parameters for ingestion, retrieval, reranking, and generation."""

    # Storage paths
    index_dir: Path = Path("data/index")

    # Chunking parameters
    chunk_size: int = 500
    chunk_overlap: int = 100

    # Local HuggingFace models
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Retrieval & fusion parameters
    dense_top_k: int = 10
    sparse_top_k: int = 10
    rrf_k: int = 60
    rrf_top_k: int = 12
    rerank_top_n: int = 4

    # Local Ollama LLM settings
    ollama_base_url: str = field(default_factory=lambda: _env_str("RAG_OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env_str("RAG_OLLAMA_MODEL", "qwen2.5:0.5b"))
    ollama_timeout_s: float = 60.0

    # AI Agent Mode settings
    agent_max_steps: int = 5
    agent_memory_turns: int = 6
    docs_dir: Path = Path("data/docs")
    notes_dir: Path = Path("data/notes")

    # Gemini OpenAI-compatible API settings (used when GEMINI_API_KEY is set or entered in UI)
    llm_api_base_url: str = field(
        default_factory=lambda: _env_str("RAG_LLM_API_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    )
    llm_api_key_env: str = field(default_factory=lambda: _env_str("RAG_LLM_API_KEY_ENV", "GEMINI_API_KEY"))
    llm_api_model: str = field(default_factory=lambda: _env_str("RAG_LLM_API_MODEL", "gemini-3.5-flash-lite"))
