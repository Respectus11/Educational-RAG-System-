# Medium-Level RAG System (Educational Edition)

A clean, framework-free ** Retrieval-Augmented Generation (RAG)** system built in Python 

1. **Structure-Aware Recursive Chunking** (`src/rag/ingestion.py`)
2. **Dense Vector Search** (`src/rag/embeddings.py` + `VectorStore` in `src/rag/stores.py`)
3. **Sparse Lexical Search (BM25)** (`BM25Store` in `src/rag/stores.py`)
4. **Reciprocal Rank Fusion (RRF)** (`src/rag/retrieval.py`)
5. **Cross-Encoder Reranking** (`src/rag/reranker.py`)
6. **Citation-Grounded Generation + Offline Fallback** (`src/rag/llm.py`)

---

## Quick Start

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install package and dependencies
pip install -e ".[dev]"

# 3. Ingest the sample knowledge base
python -m rag.cli ingest --docs data/docs

# 4. Query with full stage-by-stage trace
python -m rag.cli query "Why use Reciprocal Rank Fusion instead of raw score addition?" --explain

# 5. Run the AI Agent Mode live terminal demo
python -m rag.cli agent --demo

# 6. Or start an interactive AI Agent session
python -m rag.cli agent

# 7. Launch the Web Frontend (AI Agent Studio) in your browser
python -m rag.cli serve --port 8000 --open
```

> **Note on Ollama**: If Ollama is running locally (`ollama serve` + `ollama pull llama3.2`), the CLI uses it automatically for grounded generation. When Ollama is not running, the system automatically switches to an **Offline Extractive Fallback** so you can still inspect Dense, BM25, RRF, Cross-Encoder scores, and the exact prompt.

---

## Learning Guide: How Each Stage Works

| File | Concept | Key Takeaway |
|---|---|---|
| `src/rag/ingestion.py` | Recursive Chunking | Splits on `\n\n` -> `\n` -> `. ` -> ` ` with overlap so sentences aren't severed. |
| `src/rag/embeddings.py` | Bi-Encoder | `all-MiniLM-L6-v2` encodes chunks into unit-normalized 384-d vectors. |
| `src/rag/stores.py` | Vector & BM25 Stores | Cosine similarity = `embeddings @ query_vec`; `BM25Okapi` catches exact keywords & acronyms. |
| `src/rag/retrieval.py` | Reciprocal Rank Fusion | `1 / (k + rank)` fuses dense & sparse ranks without score-scale mismatch. |
| `src/rag/reranker.py` | Cross-Encoder | `ms-marco-MiniLM-L-6-v2` attends across `(query, passage)` together for high precision. |
| `src/rag/llm.py` | Grounded Prompting | Enforces `[source#chunk]` citations and explicit uncertainty. |
| `src/rag/pipeline.py` | Orchestrator | Connects all stages into `ingest()` and `query()` with full `RetrievalTrace`. |
| `src/rag/tools.py` | Agent Tool Registry | Exposes RAG search, document inspection, ingestion, safe math, and note-saving tools. |
| `src/rag/agent.py` | ReAct AI Agent | Analyzes requests, plans tool calls, maintains `AgentMemory`, and falls back offline cleanly. |
| `src/rag/server.py` | Web Studio Server | Zero-dependency HTTP server + JSON API serving `src/rag/web/` for browser presentation. |
