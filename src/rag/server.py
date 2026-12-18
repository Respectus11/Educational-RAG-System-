"""Lightweight, zero-dependency HTTP server for the Medium-RAG AI Agent web frontend."""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

from rag.agent import RAGAgent
from rag.config import RAGConfig
from rag.llm import check_ollama_status
from rag.models import AgentTurn, RAGResponse, ScoredChunk
from rag.pipeline import RAGPipeline

DEMO_PROMPTS: tuple[str, ...] = (
    "What documents are in the knowledge base, and why does RAG use Reciprocal Rank Fusion?",
    "Calculate the RRF score for rank 1 with k=60",
    "Save a summary of what we just discussed to rrf_demo_summary.md",
)


@dataclass
class RAGWebState:
    """Shared application state for HTTP request handlers."""

    pipeline: RAGPipeline
    agent: RAGAgent
    web_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "web")
    lock: threading.Lock = field(default_factory=threading.Lock)


def serialize_scored_chunk(item: ScoredChunk) -> dict[str, Any]:
    """Convert a ScoredChunk into a JSON-serializable dictionary for Pipeline X-Ray."""
    return {
        "rank": item.rank,
        "previous_rank": item.previous_rank,
        "score": round(float(item.score), 6),
        "citation": item.chunk.citation,
        "chunk_id": item.chunk.chunk_id,
        "source": item.chunk.source,
        "chunk_index": item.chunk.chunk_index,
        "text": item.chunk.text,
    }


def serialize_rag_response(response: RAGResponse) -> dict[str, Any]:
    """Convert a RAGResponse and its full RetrievalTrace into JSON."""
    return {
        "query": response.query,
        "answer": response.answer,
        "prompt": response.prompt,
        "used_ollama": response.used_ollama,
        "citations": response.citations,
        "trace": {
            "dense_results": [serialize_scored_chunk(i) for i in response.trace.dense_results],
            "sparse_results": [serialize_scored_chunk(i) for i in response.trace.sparse_results],
            "rrf_results": [serialize_scored_chunk(i) for i in response.trace.rrf_results],
            "reranked_results": [serialize_scored_chunk(i) for i in response.trace.reranked_results],
        },
    }


def serialize_turn(turn: AgentTurn) -> dict[str, Any]:
    """Convert an AgentTurn dataclass into a JSON-serializable dictionary."""
    return {
        "user_input": turn.user_input,
        "mode": turn.mode,
        "citations": turn.citations,
        "final_answer": turn.final_answer,
        "steps": [
            {
                "step_number": step.step_number,
                "thought": step.thought,
                "action": (
                    {"name": step.action.name, "arguments": step.action.arguments}
                    if step.action is not None
                    else None
                ),
                "observation": step.observation,
            }
            for step in turn.steps
        ],
    }


def _collect_documents(pipeline: RAGPipeline) -> dict[str, Any]:
    docs_dir = Path(pipeline.config.docs_dir)
    supported = {".txt", ".md", ".pdf"}
    disk_files = (
        sorted(p.name for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)
        if docs_dir.exists()
        else []
    )
    indexed_counts: dict[str, int] = {}
    try:
        vector_store, _ = pipeline._ensure_loaded()
        for chunk in vector_store.chunks:
            indexed_counts[chunk.source] = indexed_counts.get(chunk.source, 0) + 1
    except FileNotFoundError:
        pass

    all_names = sorted(set(disk_files) | set(indexed_counts.keys()))
    documents = [
        {
            "name": name,
            "on_disk": name in disk_files,
            "chunks": indexed_counts.get(name, 0),
        }
        for name in all_names
    ]
    return {
        "docs_dir": str(docs_dir),
        "documents": documents,
        "total_chunks": sum(indexed_counts.values()),
    }


def _make_handler(state: RAGWebState) -> type[BaseHTTPRequestHandler]:
    class RAGRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server output clean during tests and demos.
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object.")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                doc_info = _collect_documents(state.pipeline)
                cfg = state.pipeline.config
                ollama_ok, model_ready = check_ollama_status(cfg.ollama_base_url, cfg.ollama_model)
                api_key = state.pipeline.llm_client.api_key.strip() or os.environ.get(cfg.llm_api_key_env, "").strip()
                api_configured = bool(api_key and cfg.llm_api_base_url)
                active_backend = (
                    "ollama" if (ollama_ok and model_ready) else ("api" if api_configured else "offline")
                )
                self._send_json(
                    {
                        "status": "ok",
                        "indexed_chunks": doc_info["total_chunks"],
                        "ollama_model": cfg.ollama_model,
                        "ollama_base_url": cfg.ollama_base_url,
                        "ollama_available": ollama_ok,
                        "ollama_model_ready": model_ready,
                        "api_configured": api_configured,
                        "llm_api_base_url": cfg.llm_api_base_url,
                        "llm_api_model": cfg.llm_api_model,
                        "active_backend": active_backend,
                        "config": {
                            "embedding_model": cfg.embedding_model,
                            "reranker_model": cfg.reranker_model,
                            "chunk_size": cfg.chunk_size,
                            "chunk_overlap": cfg.chunk_overlap,
                            "dense_top_k": cfg.dense_top_k,
                            "sparse_top_k": cfg.sparse_top_k,
                            "rrf_k": cfg.rrf_k,
                            "rrf_top_k": cfg.rrf_top_k,
                            "rerank_top_n": cfg.rerank_top_n,
                        },
                    }
                )
                return

            if path == "/api/tools":
                tools = [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in state.agent.tools.list_tools()
                ]
                self._send_json({"tools": tools})
                return

            if path == "/api/documents":
                self._send_json(_collect_documents(state.pipeline))
                return

            if path == "/api/memory":
                with state.lock:
                    turns = [serialize_turn(t) for t in state.agent.memory.turns]
                self._send_json({"turns": turns})
                return

            if path == "/api/notes":
                notes_dir = Path(state.pipeline.config.notes_dir)
                query = parse_qs(parsed.query)
                note_name = (query.get("name") or [""])[0].strip()
                if note_name:
                    safe_name = Path(note_name).name
                    if not safe_name or safe_name != note_name or safe_name in {".", ".."}:
                        self._send_json({"error": "Invalid note filename."}, HTTPStatus.BAD_REQUEST)
                        return
                    target = (notes_dir / safe_name).resolve()
                    if not notes_dir.exists() or target.parent != notes_dir.resolve() or not target.is_file():
                        self._send_json({"error": f"Note '{safe_name}' not found."}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_json({"name": safe_name, "content": target.read_text(encoding="utf-8")})
                    return

                notes = (
                    sorted(p.name for p in notes_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"})
                    if notes_dir.exists()
                    else []
                )
                self._send_json({"notes": notes})
                return

            # Static files under web_dir
            rel_path = "index.html" if path == "/" else path.lstrip("/")
            web_root = state.web_dir.resolve()
            candidate = (web_root / rel_path).resolve()
            if not str(candidate).startswith(str(web_root)) or not candidate.is_file():
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return

            mime, _ = mimetypes.guess_type(str(candidate))
            content_type = f"{mime}; charset=utf-8" if mime and mime.startswith("text/") else (mime or "application/octet-stream")
            self._send_bytes(candidate.read_bytes(), content_type)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/query":
                try:
                    body = self._read_json_body()
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                question = str(body.get("question") or "").strip()
                if not question:
                    self._send_json({"error": "Field 'question' is required."}, HTTPStatus.BAD_REQUEST)
                    return

                with state.lock:
                    rag_response = state.pipeline.query(question)
                self._send_json(serialize_rag_response(rag_response))
                return

            if path == "/api/ingest":
                with state.lock:
                    try:
                        count = state.pipeline.ingest(state.pipeline.config.docs_dir)
                    except ValueError as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                        return
                doc_info = _collect_documents(state.pipeline)
                self._send_json({"status": "ok", "indexed_chunks": count, **doc_info})
                return

            if path == "/api/config":
                try:
                    body = self._read_json_body()
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                with state.lock:
                    cfg = state.pipeline.config
                    if "ollama_base_url" in body and str(body["ollama_base_url"]).strip():
                        cfg.ollama_base_url = str(body["ollama_base_url"]).strip().rstrip("/")
                        state.pipeline.llm_client.base_url = cfg.ollama_base_url
                    if "ollama_model" in body and str(body["ollama_model"]).strip():
                        cfg.ollama_model = str(body["ollama_model"]).strip()
                        state.pipeline.llm_client.model = cfg.ollama_model
                    if "llm_api_base_url" in body and str(body["llm_api_base_url"]).strip():
                        cfg.llm_api_base_url = str(body["llm_api_base_url"]).strip().rstrip("/")
                        state.pipeline.llm_client.api_base_url = cfg.llm_api_base_url
                    if "llm_api_model" in body and str(body["llm_api_model"]).strip():
                        cfg.llm_api_model = str(body["llm_api_model"]).strip()
                        state.pipeline.llm_client.api_model = cfg.llm_api_model
                    if "api_key" in body:
                        key_val = str(body["api_key"] or "").strip()
                        state.pipeline.llm_client.api_key = key_val
                        if key_val:
                            os.environ[cfg.llm_api_key_env] = key_val
                self._send_json({"status": "ok"})
                return

            if path == "/api/memory/clear":
                with state.lock:
                    state.agent.memory.clear()
                self._send_json({"status": "cleared", "turns": []})
                return

            if path == "/api/agent":
                try:
                    body = self._read_json_body()
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                message = str(body.get("message") or "").strip()
                if not message:
                    self._send_json({"error": "Field 'message' is required."}, HTTPStatus.BAD_REQUEST)
                    return

                with state.lock:
                    turn = state.agent.run(message)
                    memory_count = len(state.agent.memory.turns)
                payload = serialize_turn(turn)
                payload["memory_count"] = memory_count
                self._send_json(payload)
                return

            if path == "/api/demo":
                with state.lock:
                    state.agent.memory.clear()
                    turns = [serialize_turn(state.agent.run(prompt)) for prompt in DEMO_PROMPTS]
                self._send_json({"turns": turns, "memory_count": len(turns)})
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return RAGRequestHandler


def create_web_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    config: RAGConfig | None = None,
    pipeline: RAGPipeline | None = None,
    agent: RAGAgent | None = None,
) -> tuple[ThreadingHTTPServer, RAGWebState]:
    """Create a configured ThreadingHTTPServer and its shared RAGWebState."""
    active_pipeline = pipeline or RAGPipeline(config=config or RAGConfig())
    active_agent = agent or RAGAgent(pipeline=active_pipeline)
    state = RAGWebState(pipeline=active_pipeline, agent=active_agent)
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    return server, state
