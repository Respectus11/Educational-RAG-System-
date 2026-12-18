"""Tool definitions, safe execution helpers, and ToolRegistry for AI Agent Mode."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import math
import operator
from pathlib import Path
from typing import Any, Callable

from rag.pipeline import RAGPipeline

_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "round": round,
    "min": min,
    "max": max,
    "abs": abs,
    "sqrt": math.sqrt,
}


def safe_calculate(expression: str) -> float:
    """Safely evaluate a basic arithmetic expression using Python's AST."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Empty expression.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid arithmetic syntax: {exc.msg}") from exc

    def _eval_node(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ValueError("Division by zero.")
            return _ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in calculate.")
            args = [_eval_node(arg) for arg in node.args]
            return float(_ALLOWED_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported operation in expression: {ast.dump(node)}")

    return float(_eval_node(tree))


@dataclass(slots=True)
class ToolResult:
    """Structured output returned by an agent tool."""

    output: str
    citations: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Tool:
    """Descriptor and callable for a single agent tool."""

    name: str
    description: str
    parameters: dict[str, str]
    handler: Callable[..., ToolResult]


class ToolRegistry:
    """Registry of practical tools connected to the RAGPipeline and workspace."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline
        self._tools: dict[str, Tool] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            Tool(
                name="search_knowledge_base",
                description="Search the indexed RAG knowledge base using Hybrid Search (Dense + BM25 + RRF + Cross-Encoder Reranking).",
                parameters={"query": "Search query string", "top_n": "Optional integer (default 3)"},
                handler=self._search_knowledge_base,
            )
        )
        self.register(
            Tool(
                name="list_documents",
                description="List available documents in docs_dir and indexed chunk counts per source.",
                parameters={},
                handler=self._list_documents,
            )
        )
        self.register(
            Tool(
                name="read_document",
                description="Read indexed chunks from a specific document source name (e.g. 'rag_architecture.md').",
                parameters={"source": "Filename of the document to inspect"},
                handler=self._read_document,
            )
        )
        self.register(
            Tool(
                name="ingest_documents",
                description="Ingest or re-index .txt, .md, and .pdf files from a documents directory.",
                parameters={"docs_dir": "Optional directory path (defaults to configured docs_dir)"},
                handler=self._ingest_documents,
            )
        )
        self.register(
            Tool(
                name="calculate",
                description="Safely evaluate an arithmetic expression (supports +, -, *, /, **, round, min, max, abs, sqrt).",
                parameters={"expression": "Math expression, e.g. '1 / (60 + 1)'"},
                handler=self._calculate,
            )
        )
        self.register(
            Tool(
                name="save_note",
                description="Save a markdown or text note/report into the configured notes directory.",
                parameters={"filename": "Note filename, e.g. 'summary.md'", "content": "Markdown or text content"},
                handler=self._save_note,
            )
        )

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def describe_for_prompt(self) -> str:
        lines: list[str] = []
        for tool in self._tools.values():
            params = ", ".join(f"{k}: {v}" for k, v in tool.parameters.items()) or "none"
            lines.append(f"- {tool.name}({params}): {tool.description}")
        return "\n".join(lines)

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools.keys())
            return ToolResult(output=f"Error: Unknown tool '{name}'. Available tools: {available}")
        kwargs = arguments or {}
        try:
            return tool.handler(**kwargs)
        except TypeError as exc:
            return ToolResult(output=f"Error calling '{name}': {exc}")
        except Exception as exc:  # pragma: no cover - defensive boundary for live CLI
            return ToolResult(output=f"Tool '{name}' failed: {exc}")

    def _search_knowledge_base(self, query: str, top_n: int = 3) -> ToolResult:
        try:
            response = self.pipeline.query(query)
        except FileNotFoundError:
            return ToolResult(
                output="Knowledge base index not found. Run ingest_documents first to index documents."
            )

        selected = response.trace.reranked_results[: max(1, int(top_n))]
        if not selected:
            return ToolResult(output="No relevant passages found in the knowledge base.")

        lines = [f"Top {len(selected)} reranked passages for '{query}':"]
        citations: list[str] = []
        for item in selected:
            citations.append(item.chunk.citation)
            lines.append(f"[{item.chunk.citation}] (rerank_score={item.score:.4f}): {item.chunk.text.strip()}")
        return ToolResult(output="\n\n".join(lines), citations=citations)

    def _list_documents(self) -> ToolResult:
        docs_dir = Path(self.pipeline.config.docs_dir)
        supported = {".txt", ".md", ".pdf"}
        disk_files = (
            sorted(p.name for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)
            if docs_dir.exists()
            else []
        )

        indexed_counts: dict[str, int] = {}
        try:
            vector_store, _ = self.pipeline._ensure_loaded()
            for chunk in vector_store.chunks:
                indexed_counts[chunk.source] = indexed_counts.get(chunk.source, 0) + 1
        except FileNotFoundError:
            pass

        lines = [f"Documents directory: {docs_dir}"]
        if disk_files:
            lines.append("Files on disk: " + ", ".join(disk_files))
        else:
            lines.append("Files on disk: (none)")

        if indexed_counts:
            summary = ", ".join(f"{src} ({cnt} chunks)" for src, cnt in sorted(indexed_counts.items()))
            lines.append(f"Indexed sources ({sum(indexed_counts.values())} total chunks): {summary}")
        else:
            lines.append("Indexed sources: (index not built yet)")
        return ToolResult(output="\n".join(lines))

    def _read_document(self, source: str) -> ToolResult:
        target = Path(source).name
        try:
            vector_store, _ = self.pipeline._ensure_loaded()
        except FileNotFoundError:
            return ToolResult(output="Knowledge base index not found. Run ingest_documents first.")

        matching = [c for c in vector_store.chunks if c.source.lower() == target.lower()]
        if not matching:
            available = sorted({c.source for c in vector_store.chunks})
            return ToolResult(
                output=f"Document '{target}' not found in index. Available sources: {', '.join(available)}"
            )

        preview = matching[:6]
        citations = [c.citation for c in preview]
        lines = [f"Document '{matching[0].source}' ({len(matching)} chunks total, showing {len(preview)}):"]
        for chunk in preview:
            lines.append(f"[{chunk.citation}]\n{chunk.text.strip()}")
        return ToolResult(output="\n\n".join(lines), citations=citations)

    def _ingest_documents(self, docs_dir: str = "") -> ToolResult:
        target_dir = Path(docs_dir) if docs_dir else self.pipeline.config.docs_dir
        count = self.pipeline.ingest(target_dir)
        return ToolResult(output=f"Successfully indexed {count} chunks from '{target_dir}'.")

    def _calculate(self, expression: str) -> ToolResult:
        value = safe_calculate(expression)
        formatted = str(int(value)) if value.is_integer() else f"{value:.6f}".rstrip("0").rstrip(".")
        return ToolResult(output=f"{expression.strip()} = {formatted}")

    def _save_note(self, filename: str, content: str) -> ToolResult:
        notes_dir = Path(self.pipeline.config.notes_dir)
        notes_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name.strip()
        if not safe_name or safe_name in {".", ".."}:
            raise ValueError("Invalid note filename.")
        if Path(safe_name).suffix.lower() not in {".md", ".txt"}:
            safe_name = f"{safe_name}.md"
        dest = (notes_dir / safe_name).resolve()
        if dest.parent != notes_dir.resolve():
            raise ValueError("Path traversal is not allowed.")
        dest.write_text(content.strip() + "\n", encoding="utf-8")
        return ToolResult(output=f"Saved note to '{notes_dir / safe_name}' ({len(content.strip())} chars).")
