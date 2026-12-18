"""Rich-powered CLI for ingesting documents, querying, and tracing every RAG stage."""

import argparse
import json
from pathlib import Path
import webbrowser

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from rag.agent import RAGAgent
from rag.config import RAGConfig
from rag.models import AgentStep, AgentTurn, RAGResponse, ScoredChunk
from rag.pipeline import RAGPipeline
from rag.server import create_web_server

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


def _render_agent_step(step: AgentStep) -> None:
    console.print(f"\n[bold magenta]Step {step.step_number}[/bold magenta] [cyan]Thought:[/cyan] {step.thought}")
    if step.action is not None:
        args_str = json.dumps(step.action.arguments, ensure_ascii=False)
        console.print(f"  [bold yellow]→ Tool Call:[/bold yellow] [green]{step.action.name}[/green]({args_str})")
        obs_preview = step.observation.strip()
        if len(obs_preview) > 550:
            obs_preview = obs_preview[:547] + "..."
        console.print(Panel(Text(obs_preview), title="Observation", border_style="dim green", padding=(0, 1)))


def _print_agent_turn(turn: AgentTurn) -> None:
    mode_map = {
        "ollama": "Ollama Agent",
        "api": "LLM API Agent",
        "offline": "Offline Agent Fallback",
    }
    mode_label = mode_map.get(turn.mode, turn.mode)
    console.print(
        Panel(
            Text(turn.final_answer),
            title=f"Agent Final Answer ({mode_label})",
            subtitle=f"Citations: {', '.join(turn.citations) or 'None'}",
            border_style="bright_blue",
        )
    )


def _print_agent_tools(agent: RAGAgent) -> None:
    table = Table(title="Available Agent Tools", show_lines=False, expand=True)
    table.add_column("Tool", style="bold green", width=24)
    table.add_column("Description", style="white")
    for tool in agent.tools.list_tools():
        table.add_row(tool.name, tool.description)
    console.print(table)


def _print_agent_memory(agent: RAGAgent) -> None:
    if not agent.memory.turns:
        console.print("[dim]Conversation memory is currently empty.[/dim]")
        return
    table = Table(title=f"Conversation Memory ({len(agent.memory.turns)} turns)", show_lines=False, expand=True)
    table.add_column("#", style="bold cyan", width=3)
    table.add_column("User Request", style="yellow", ratio=2)
    table.add_column("Citations", style="green", ratio=1)
    table.add_column("Answer Preview", style="white", ratio=2)
    for idx, turn in enumerate(agent.memory.turns, start=1):
        table.add_row(
            str(idx),
            _truncate(turn.user_input, 50),
            ", ".join(turn.citations) or "-",
            _truncate(turn.final_answer, 60),
        )
    console.print(table)


def _run_agent_demo(agent: RAGAgent) -> None:
    demo_prompts = [
        "What documents are in the knowledge base, and why does RAG use Reciprocal Rank Fusion?",
        "Calculate the RRF score for rank 1 with k=60",
        "Save a summary of what we just discussed to rrf_demo_summary.md",
    ]
    console.print(
        Panel(
            "Running a 3-turn live presentation demo showing:\n"
            "1. Request analysis & multi-tool planning (list_documents + search_knowledge_base)\n"
            "2. Tool-based math computation (calculate)\n"
            "3. Conversation memory + artifact creation (save_note)",
            title="AI Agent Mode — Live Terminal Demo",
            border_style="bright_cyan",
        )
    )
    _print_agent_tools(agent)
    for idx, prompt in enumerate(demo_prompts, start=1):
        console.print(f"\n[bold yellow]Demo Turn {idx} — User>[/bold yellow] {prompt}")
        turn = agent.run(prompt, on_step=_render_agent_step)
        _print_agent_turn(turn)
    console.print()
    _print_agent_memory(agent)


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

    agent_cmd = subparsers.add_parser("agent", help="Interactive AI Agent Mode with tools & memory")
    agent_cmd.add_argument("--demo", action="store_true", help="Run a 3-turn guided terminal demo")

    agent_ask_cmd = subparsers.add_parser("agent-ask", help="Run a single AI Agent request")
    agent_ask_cmd.add_argument("question", help="Task or question for the AI agent")

    serve_cmd = subparsers.add_parser("serve", help="Start the Web Frontend & AI Agent Studio")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_cmd.add_argument("--open", action="store_true", help="Open the studio in your default browser")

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

    if args.command == "agent":
        agent = RAGAgent(pipeline=pipeline)
        if args.demo:
            _run_agent_demo(agent)
            return 0

        console.print(
            Panel(
                "Commands: [bold]/tools[/bold] (list tools), [bold]/memory[/bold] (show context), "
                "[bold]/clear[/bold] (reset memory), [bold]exit[/bold] (quit)",
                title="AI Agent Mode (RAG + Tools + Memory)",
                border_style="bright_cyan",
            )
        )
        _print_agent_tools(agent)
        while True:
            try:
                user_input = console.input("\n[bold yellow]You>[/bold yellow] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in {"exit", "quit"}:
                break
            if user_input.lower() == "/tools":
                _print_agent_tools(agent)
                continue
            if user_input.lower() == "/memory":
                _print_agent_memory(agent)
                continue
            if user_input.lower() == "/clear":
                agent.memory.clear()
                console.print("[green]Conversation memory cleared.[/green]")
                continue
            turn = agent.run(user_input, on_step=_render_agent_step)
            _print_agent_turn(turn)
        return 0

    if args.command == "agent-ask":
        agent = RAGAgent(pipeline=pipeline)
        turn = agent.run(args.question, on_step=_render_agent_step)
        _print_agent_turn(turn)
        return 0

    if args.command == "serve":
        server, _ = create_web_server(host=args.host, port=args.port, pipeline=pipeline)
        url = f"http://{args.host}:{args.port}"
        console.print(
            Panel(
                f"Serving [bold cyan]Medium-RAG AI Agent Studio[/bold cyan] at [bold underline]{url}[/bold underline]\n"
                "Press [bold]Ctrl+C[/bold] to stop.",
                title="Web Frontend Running",
                border_style="bright_green",
            )
        )
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            console.print("\n[yellow]Shutting down web server...[/yellow]")
        finally:
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
