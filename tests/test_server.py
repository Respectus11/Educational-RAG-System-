"""Integration tests for the Medium-RAG Web Frontend & JSON API server."""

from pathlib import Path
import threading

import httpx
import numpy as np

from rag.config import RAGConfig
from rag.llm import OllamaClient
from rag.models import ScoredChunk
from rag.pipeline import RAGPipeline
from rag.server import create_web_server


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


def test_web_server_endpoints_and_demo(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "fusion.md").write_text(
        "Reciprocal Rank Fusion (RRF) combines dense and BM25 rankings using 1 / (k + rank).",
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

    server, _ = create_web_server(host="127.0.0.1", port=0, pipeline=pipeline)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "Hybrid RAG Workbench" in home.text

            app_js = client.get("/app.js")
            assert app_js.status_code == 200

            health = client.get("/api/health").json()
            assert health["status"] == "ok"
            assert health["indexed_chunks"] == 1
            assert health["active_backend"] in {"ollama", "api", "offline"}
            assert "config" in health

            query_res = client.post("/api/query", json={"question": "What is RRF?"}).json()
            assert "fusion.md#0" in query_res["citations"]
            assert len(query_res["trace"]["dense_results"]) >= 1
            assert isinstance(query_res["trace"]["sparse_results"], list)
            assert len(query_res["trace"]["rrf_results"]) >= 1
            assert len(query_res["trace"]["reranked_results"]) >= 1

            ingest_res = client.post("/api/ingest", json={}).json()
            assert ingest_res["status"] == "ok"
            assert ingest_res["indexed_chunks"] == 1

            tools = client.get("/api/tools").json()
            assert len(tools["tools"]) == 6

            docs = client.get("/api/documents").json()
            assert docs["documents"][0]["name"] == "fusion.md"
            assert docs["documents"][0]["chunks"] == 1

            agent_res = client.post("/api/agent", json={"message": "Calculate 1 / (60 + 1)"}).json()
            assert "0.016393" in agent_res["final_answer"]
            assert agent_res["memory_count"] == 1

            mem = client.get("/api/memory").json()
            assert len(mem["turns"]) == 1

            cleared = client.post("/api/memory/clear", json={}).json()
            assert cleared["status"] == "cleared"
            assert client.get("/api/memory").json()["turns"] == []

            demo = client.post("/api/demo", json={}).json()
            assert len(demo["turns"]) == 3

            notes = client.get("/api/notes").json()
            assert "rrf_demo_summary.md" in notes["notes"]

            note_body = client.get("/api/notes", params={"name": "rrf_demo_summary.md"}).json()
            assert "0.016393" in note_body["content"]

            traversal = client.get("/api/notes", params={"name": "../secret.txt"})
            assert traversal.status_code == 400
    finally:
        server.shutdown()
        server.server_close()
