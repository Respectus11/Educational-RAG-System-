"""Central configuration for the medium-level RAG pipeline."""

from dataclasses import dataclass
from pathlib import Path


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
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_s: float = 60.0
