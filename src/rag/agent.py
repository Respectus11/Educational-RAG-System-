"""ReAct AI Agent with conversation memory, tool use, and offline fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Protocol

import httpx

from rag.config import RAGConfig
from rag.models import AgentStep, AgentTurn, ToolCall
from rag.pipeline import RAGPipeline
from rag.tools import ToolRegistry


class AgentLLMBackend(Protocol):
    """Minimal chat interface for the ReAct agent."""

    def chat(self, messages: list[dict[str, str]]) -> tuple[str, str]:
        """Return (raw_response_text, mode_label) or ('', '') when unavailable."""


class OllamaAndAPIBackend:
    """Tries local Ollama /api/chat first, then optional OpenAI-compatible API."""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    def chat(self, messages: list[dict[str, str]]) -> tuple[str, str]:
        # 1. Try local Ollama /api/chat
        ollama_url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        ollama_payload = {
            "model": self.config.ollama_model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        }
        try:
            resp = httpx.post(ollama_url, json=ollama_payload, timeout=self.config.ollama_timeout_s)
            resp.raise_for_status()
            data = resp.json()
            content = ((data.get("message") or {}).get("content") or "").strip()
            if content:
                return content, "ollama"
        except (httpx.HTTPError, ValueError):
            pass

        # 2. Try optional OpenAI-compatible API if key env var is configured
        api_key = os.environ.get(self.config.llm_api_key_env, "").strip()
        if api_key:
            api_url = f"{self.config.llm_api_base_url.rstrip('/')}/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}"}
            api_payload = {
                "model": self.config.llm_api_model,
                "messages": messages,
                "temperature": 0.1,
            }
            try:
                resp = httpx.post(
                    api_url,
                    json=api_payload,
                    headers=headers,
                    timeout=self.config.ollama_timeout_s,
                )
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    content = ((choices[0].get("message") or {}).get("content") or "").strip()
                    if content:
                        return content, "api"
            except (httpx.HTTPError, ValueError):
                pass

        return "", ""


class AgentMemory:
    """Sliding-window conversation memory across agent turns."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max(1, max_turns)
        self.turns: list[AgentTurn] = []

    def add(self, turn: AgentTurn) -> None:
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def clear(self) -> None:
        self.turns.clear()

    @property
    def last_turn(self) -> AgentTurn | None:
        return self.turns[-1] if self.turns else None

    def format_context(self) -> str:
        if not self.turns:
            return "(No prior conversation turns.)"
        lines: list[str] = []
        for idx, turn in enumerate(self.turns, start=1):
            cites = ", ".join(turn.citations) if turn.citations else "none"
            preview = " ".join(turn.final_answer.split())
            if len(preview) > 220:
                preview = preview[:217] + "..."
            lines.append(f"Turn {idx} User: {turn.user_input}")
            lines.append(f"Turn {idx} Assistant (citations: {cites}): {preview}")
        return "\n".join(lines)


def parse_agent_json(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from LLM output, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None


class RAGAgent:
    """ReAct AI Agent integrated with RAGPipeline, tools, and conversation memory."""

    def __init__(
        self,
        pipeline: RAGPipeline,
        tools: ToolRegistry | None = None,
        memory: AgentMemory | None = None,
        llm: AgentLLMBackend | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = pipeline.config
        self.tools = tools or ToolRegistry(pipeline)
        self.memory = memory or AgentMemory(max_turns=self.config.agent_memory_turns)
        self.llm: AgentLLMBackend = llm or OllamaAndAPIBackend(self.config)

    def _build_system_prompt(self) -> str:
        return (
            "You are an intelligent AI Agent integrated with a local RAG knowledge base.\n"
            "Analyze the user's request, check conversation memory, decide the next step, and use tools when needed.\n\n"
            "Available tools:\n"
            f"{self.tools.describe_for_prompt()}\n\n"
            "Respond ONLY with a valid JSON object in one of these two formats:\n"
            '1) To call a tool:\n'
            '{"thought": "brief reasoning", "action": {"name": "tool_name", "arguments": {"arg": "val"}}}\n'
            '2) When you have enough information to answer:\n'
            '{"thought": "brief reasoning", "final_answer": "your clear, cited answer"}\n\n'
            "Rules:\n"
            "- Always cite knowledge base facts using exact [source#chunk] tags.\n"
            "- Use conversation history to resolve follow-up references like 'that', 'it', or 'save this'.\n"
        )

    def run(
        self,
        user_input: str,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> AgentTurn:
        """Execute one user request through the ReAct loop (with offline fallback)."""
        steps: list[AgentStep] = []
        citations: list[str] = []
        mode = "ollama"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._build_system_prompt()},
            {
                "role": "user",
                "content": (
                    f"Conversation Memory:\n{self.memory.format_context()}\n\n"
                    f"Current Request: {user_input}"
                ),
            },
        ]

        for step_num in range(1, self.config.agent_max_steps + 1):
            raw_reply, detected_mode = self.llm.chat(messages)
            if not raw_reply:
                if step_num == 1:
                    return self._run_offline(user_input, on_step=on_step)
                break

            mode = detected_mode or mode
            parsed = parse_agent_json(raw_reply)
            if parsed is None:
                step = AgentStep(
                    step_number=step_num,
                    thought="Received direct text response from LLM.",
                    action=None,
                    observation="",
                )
                steps.append(step)
                if on_step:
                    on_step(step)
                turn = AgentTurn(
                    user_input=user_input,
                    steps=steps,
                    final_answer=raw_reply,
                    citations=list(dict.fromkeys(citations)),
                    mode=mode,
                )
                self.memory.add(turn)
                return turn

            thought = str(parsed.get("thought") or "Analyzing next step.")
            if "final_answer" in parsed and parsed["final_answer"]:
                final_answer = str(parsed["final_answer"]).strip()
                step = AgentStep(step_number=step_num, thought=thought, action=None, observation="")
                steps.append(step)
                if on_step:
                    on_step(step)
                turn = AgentTurn(
                    user_input=user_input,
                    steps=steps,
                    final_answer=final_answer,
                    citations=list(dict.fromkeys(citations)),
                    mode=mode,
                )
                self.memory.add(turn)
                return turn

            action_obj = parsed.get("action")
            if isinstance(action_obj, dict) and action_obj.get("name"):
                tool_name = str(action_obj["name"])
                raw_args = action_obj.get("arguments")
                tool_args = raw_args if isinstance(raw_args, dict) else {}
                tool_call = ToolCall(name=tool_name, arguments=tool_args)
                result = self.tools.execute(tool_name, tool_args)
                citations.extend(result.citations)

                step = AgentStep(
                    step_number=step_num,
                    thought=thought,
                    action=tool_call,
                    observation=result.output,
                )
                steps.append(step)
                if on_step:
                    on_step(step)

                messages.append({"role": "assistant", "content": raw_reply})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Observation from {tool_name}:\n{result.output}\n\nDecide the next step.",
                    }
                )
            else:
                break

        fallback_summary = "\n\n".join(s.observation for s in steps if s.observation) or (
            "Reached maximum agent steps without a final answer."
        )
        turn = AgentTurn(
            user_input=user_input,
            steps=steps,
            final_answer=fallback_summary,
            citations=list(dict.fromkeys(citations)),
            mode=mode,
        )
        self.memory.add(turn)
        return turn

    # ------------------------------------------------------------------
    # Offline Deterministic Agent Fallback (for zero-dependency demos)
    # ------------------------------------------------------------------

    def _run_offline(
        self,
        user_input: str,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> AgentTurn:
        """Analyze request, plan tool calls, maintain context, and synthesize an answer offline."""
        lower = user_input.lower()
        steps: list[AgentStep] = []
        citations: list[str] = []
        observations: list[str] = []
        step_num = 1

        def _exec_step(thought: str, name: str, args: dict[str, Any]) -> str:
            nonlocal step_num
            res = self.tools.execute(name, args)
            citations.extend(res.citations)
            observations.append(res.output)
            step = AgentStep(
                step_number=step_num,
                thought=thought,
                action=ToolCall(name=name, arguments=args),
                observation=res.output,
            )
            steps.append(step)
            if on_step:
                on_step(step)
            step_num += 1
            return res.output

        # 1. Ingestion intent
        if any(kw in lower for kw in ("ingest", "re-index", "reindex", "index documents")):
            _exec_step(
                "User asked to ingest/index documents into the knowledge base.",
                "ingest_documents",
                {},
            )

        # 2. List documents intent
        if any(
            phrase in lower
            for phrase in ("list doc", "what doc", "which doc", "what files", "available doc", "knowledge base")
        ) and not re.search(r"\bsave\b", lower):
            _exec_step(
                "User wants to see what documents are available in the knowledge base.",
                "list_documents",
                {},
            )

        # 3. Specific document inspection intent
        doc_match = re.search(r"([a-zA-Z0-9_\-]+\.(?:md|txt|pdf))", user_input)
        wants_save = any(kw in lower for kw in ("save", "write", "export"))
        if doc_match and not wants_save:
            _exec_step(
                f"User referenced '{doc_match.group(1)}'; inspecting its indexed chunks.",
                "read_document",
                {"source": doc_match.group(1)},
            )

        # 4. Calculation intent
        calc_expr = self._extract_math_expression(user_input)
        if calc_expr:
            _exec_step(
                f"Detected a mathematical computation request: '{calc_expr}'.",
                "calculate",
                {"expression": calc_expr},
            )

        # 5. Knowledge-base search intent (skip if purely math, purely list, or purely save-from-memory)
        pure_list = any(p in lower for p in ("what doc", "list doc", "which doc", "what files")) and "?" not in lower.replace(
            "what documents", ""
        )
        refers_to_memory = any(p in lower for p in ("what we discussed", "we just discussed", "above", "previous", "conversation"))
        is_pure_save = wants_save and self.memory.last_turn is not None and (
            refers_to_memory
            or not any(kw in lower for kw in ("explain", "what", "how", "why", "research", "find", "search", "compare"))
        )
        if not calc_expr and not pure_list and not is_pure_save and not (doc_match and not wants_save):
            query = self._resolve_query_with_memory(user_input)
            _exec_step(
                f"Need factual context from the RAG knowledge base for: '{query}'.",
                "search_knowledge_base",
                {"query": query, "top_n": 3},
            )
        elif calc_expr and any(kw in lower for kw in ("explain", "why", "what is", "how does", "rrf", "rag")):
            query = self._resolve_query_with_memory(user_input)
            _exec_step(
                f"User also asked for conceptual context; searching knowledge base for '{query}'.",
                "search_knowledge_base",
                {"query": query, "top_n": 2},
            )

        # 6. Save note intent
        if wants_save:
            filename = self._extract_note_filename(user_input)
            note_content = self._compose_note_content(user_input, observations)
            _exec_step(
                f"User requested saving the findings to '{filename}'.",
                "save_note",
                {"filename": filename, "content": note_content},
            )

        # Ensure at least one step ran if nothing matched
        if not steps:
            query = self._resolve_query_with_memory(user_input)
            _exec_step(
                f"Searching knowledge base for '{query}'.",
                "search_knowledge_base",
                {"query": query, "top_n": 3},
            )

        final_answer = self._synthesize_offline_answer(user_input, observations, citations)
        final_step = AgentStep(
            step_number=step_num,
            thought="All required tool observations gathered; synthesizing final grounded response.",
            action=None,
            observation="",
        )
        steps.append(final_step)
        if on_step:
            on_step(final_step)

        turn = AgentTurn(
            user_input=user_input,
            steps=steps,
            final_answer=final_answer,
            citations=list(dict.fromkeys(citations)),
            mode="offline",
        )
        self.memory.add(turn)
        return turn

    def _resolve_query_with_memory(self, user_input: str) -> str:
        """Augment follow-up pronouns ('that', 'it', 'those') using previous turn context."""
        lower = user_input.lower()
        has_pronoun = bool(re.search(r"\b(it|that|this|those|them|previous)\b", lower))
        if has_pronoun and self.memory.last_turn is not None:
            return f"{user_input} (context: {self.memory.last_turn.user_input})"
        return user_input

    @staticmethod
    def _extract_math_expression(text: str) -> str | None:
        """Extract an explicit arithmetic expression or RRF formula from user text."""
        rrf_match = re.search(r"rrf\s+score.*?\brank\s*=?\s*(\d+).*?\bk\s*=?\s*(\d+)", text, flags=re.I)
        if rrf_match:
            rank, k = rrf_match.group(1), rrf_match.group(2)
            return f"1 / ({k} + {rank})"

        expr_match = re.search(r"([0-9]+(?:\.[0-9]+)?(?:\s*[\+\-\*/\^]\s*|\s*\*\*\s*)[0-9\(\)\.\s\+\-\*/]+)", text)
        if expr_match:
            candidate = expr_match.group(1).strip().replace("^", "**")
            if any(op in candidate for op in ("+", "-", "*", "/")):
                return candidate
        return None

    @staticmethod
    def _extract_note_filename(text: str) -> str:
        match = re.search(r"(?:to|as|named|file)\s+([a-zA-Z0-9_\-]+\.(?:md|txt))", text, flags=re.I)
        if match:
            return match.group(1)
        any_file = re.search(r"([a-zA-Z0-9_\-]+\.(?:md|txt))", text)
        if any_file:
            return any_file.group(1)
        return "agent_summary.md"

    def _compose_note_content(self, user_input: str, observations: list[str]) -> str:
        sections = [f"# Agent Note\n\n**Request:** {user_input}\n"]
        if observations:
            sections.append("## Tool Findings\n" + "\n\n".join(observations))
        if self.memory.turns:
            history_lines = [
                f"### Turn {idx}: {t.user_input}\n{t.final_answer}"
                for idx, t in enumerate(self.memory.turns, start=1)
            ]
            sections.append("## Conversation Summary\n" + "\n\n".join(history_lines))
        return "\n\n".join(sections)

    @staticmethod
    def _synthesize_offline_answer(user_input: str, observations: list[str], citations: list[str]) -> str:
        if not observations:
            return "[Offline Agent] No observations were produced."
        cite_str = f" (Sources: {', '.join(dict.fromkeys(citations))})" if citations else ""
        body = "\n\n".join(observations)
        return f"[Offline Agent]{cite_str}\n\n{body}"
