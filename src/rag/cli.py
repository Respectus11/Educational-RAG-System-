"""Rich-powered CLI for ingesting documents, querying, and tracing every RAG stage."""

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from rag.config import RAGConfig
from rag.models import RAGResponse, ScoredChunk
from rag.pipeline import RAGPipeline

console = Console()


def _truncate(text: str, limit: int = 72) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _render_stage_table(title: str, items: list[ScoredChunk], show_shift: bool = False) -> Table:
    table = Table(title=title, show_lines=False, expand=True)
    table.add_column("Rank", style="bold cyan", width=6)
    if show_shift:
        table.add_column("Shift", style="magenta", width=7)
    table.add_column("Citation", style="green", width=26)
    table.add_column("Score", style="yellow", width=10)
    table.add_column("Preview", style="white")

    for item in items:
        row: list[str] = [str(item.rank)]
        if show_shift:
            if item.previous_rank is None:
                shift = "-"
            elif item.previous_rank > item.rank:
                shift = f"+{item.previous_rank - item.rank}"
            elif item.previous_rank < item.rank:
                shift = f"-{item.rank - item.previous_rank}"
            else:
                shift = "="
            row.append(shift)
        row.extend([item.chunk.citation, f"{item.score:.4f}", _truncate(item.chunk.text)])
        table.add_row(*row)
    return table


def _print_response(response: RAGResponse, explain: bool) -> None:
    if explain:
        console.print()
        console.print(_render_stage_table("1. Dense Vector Search (Cosine)", response.trace.dense_results[:5]))
        console.print(_render_stage_table("2. Sparse Lexical Search (BM25)", response.trace.sparse_results[:5]))
        console.print(_render_stage_table("3. Reciprocal Rank Fusion (RRF)", response.trace.rrf_results[:6]))
        console.print(
            _render_stage_table(
                "4. Cross-Encoder Reranked Top-N",
                response.trace.reranked_results,
                show_shift=True,
            )
        )
        console.print(Panel(Text(response.prompt), title="5. Grounded Prompt Sent to LLM", border_style="dim"))

    mode_label = "Ollama LLM" if response.used_ollama else "Offline Fallback"
    console.print(
        Panel(
            Text(response.answer),
            title=f"Answer ({mode_label})",
            subtitle=f"Citations: {', '.join(response.citations) or 'None'}",
            border_style="bright_blue",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description="Medium-Level Educational RAG CLI")
    parser.add_argument("--index-dir", default="data/index", help="Directory for persisted index")
    parser.add_argument("--model", default="llama3.2", help="Ollama model name")

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = subparsers.add_parser("ingest", help="Ingest .txt, .md, and .pdf documents")
    ingest_cmd.add_argument("--docs", default="data/docs", help="Path to documents directory")

    query_cmd = subparsers.add_parser("query", help="Run a single RAG query")
    query_cmd.add_argument("question", help="Question to ask")
    query_cmd.add_argument("--explain", action="store_true", help="Show stage-by-stage trace")

    chat_cmd = subparsers.add_parser("chat", help="Interactive RAG chat loop")
    chat_cmd.add_argument("--explain", action="store_true", help="Show stage-by-stage trace")

    args = parser.parse_args(argv)
    config = RAGConfig(index_dir=Path(args.index_dir), ollama_model=args.model)
    pipeline = RAGPipeline(config=config)

    if args.command == "ingest":
        count = pipeline.ingest(args.docs)
        console.print(f"[bold green]Indexed {count} chunks[/bold green] into '{config.index_dir}'.")
        return 0

    if args.command == "query":
        response = pipeline.query(args.question)
        _print_response(response, explain=args.explain)
        return 0

    if args.command == "chat":
        console.print("[bold cyan]Interactive RAG Chat[/bold cyan] (type 'exit' or 'quit' to stop)")
        while True:
            try:
                question = console.input("\n[bold yellow]You>[/bold yellow] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question or question.lower() in {"exit", "quit"}:
                break
            response = pipeline.query(question)
            _print_response(response, explain=args.explain)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
