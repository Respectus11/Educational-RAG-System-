"""Prompt construction, local Ollama client, and offline extractive fallback."""

import re
import httpx

from rag.models import ScoredChunk
from rag.stores import tokenize


def build_rag_prompt(query: str, contexts: list[ScoredChunk]) -> str:
    """Build a strict, citation-grounded prompt from reranked context chunks."""
    if not contexts:
        context_block = "(No relevant context passages were retrieved.)"
    else:
        sections = [
            f"[{item.chunk.citation}] (rerank_score={item.score:.3f})\n{item.chunk.text}"
            for item in contexts
        ]
        context_block = "\n\n---\n\n".join(sections)

    return (
        "You are a precise technical assistant. Answer the user's question using ONLY "
        "the provided context passages below.\n"
        "Rules:\n"
        "1. Cite every factual claim inline using the exact bracketed tag, e.g. [source#0].\n"
        "2. If the context does not contain enough information, say so explicitly.\n"
        "3. Do not invent facts or cite sources not listed below.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )


class OllamaClient:
    """Minimal HTTP client for local Ollama generation with OpenAI-compatible and offline fallback."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:0.5b",
        timeout_s: float = 60.0,
        api_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env: str = "GEMINI_API_KEY",
        api_model: str = "gemini-3.5-flash-lite",
        api_key: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.api_model = api_model
        self.api_key = api_key

    def generate(self, prompt: str) -> tuple[str, bool]:
        """Return (answer_text, used_llm). Tries Ollama first, then optional OpenAI-compatible API."""
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        try:
            response = httpx.post(url, json=payload, timeout=self.timeout_s)
            response.raise_for_status()
            data = response.json()
            text = (data.get("response") or "").strip()
            if text:
                return text, True
        except (httpx.HTTPError, ValueError):
            pass

        import os

        active_key = self.api_key.strip() or os.environ.get(self.api_key_env, "").strip()
        if active_key and self.api_base_url:
            api_url = f"{self.api_base_url}/chat/completions"
            headers = {"Authorization": f"Bearer {active_key}"}
            api_payload = {
                "model": self.api_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            try:
                response = httpx.post(api_url, json=api_payload, headers=headers, timeout=self.timeout_s)
                response.raise_for_status()
                data = response.json()
                choices = data.get("choices") or []
                if choices:
                    text = ((choices[0].get("message") or {}).get("content") or "").strip()
                    if text:
                        return text, True
            except (httpx.HTTPError, ValueError):
                pass
        return "", False


def check_ollama_status(base_url: str, model: str, timeout_s: float = 0.6) -> tuple[bool, bool]:
    """Return (ollama_reachable, requested_model_installed) without raising."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        models = [str(m.get("name") or "") for m in (data.get("models") or [])]
        target = model.strip()
        ready = any(name == target or name.startswith(f"{target}:") or target.split(":")[0] == name.split(":")[0] and ":" not in target for name in models)
        return True, ready
    except (httpx.HTTPError, ValueError):
        return False, False


def offline_extractive_answer(query: str, contexts: list[ScoredChunk]) -> str:
    """Deterministic extractive fallback when Ollama is not running.

    Selects the most query-overlapping sentences from the top reranked chunks
    and attaches their exact citations so the pipeline remains inspectable offline.
    """
    if not contexts:
        return "[Offline Fallback] No relevant context chunks were found for your query."

    query_terms = set(tokenize(query))
    scored_sentences: list[tuple[int, str, str]] = []
    seen_sentences: set[str] = set()

    for item in contexts:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", item.chunk.text.strip())
        for sent in sentences:
            clean = sent.strip()
            if len(clean) < 20 or clean.startswith("#") or clean in seen_sentences:
                continue
            seen_sentences.add(clean)
            overlap = len(query_terms & set(tokenize(clean)))
            scored_sentences.append((overlap, clean, item.chunk.citation))

    scored_sentences.sort(key=lambda row: row[0], reverse=True)
    top_hits = scored_sentences[:3] if scored_sentences else []

    if not top_hits:
        top = contexts[0]
        return f"[Offline Fallback — Ollama not running]\n{top.chunk.text} [{top.chunk.citation}]"

    bullets = "\n".join(f"- {sent} [{citation}]" for _, sent, citation in top_hits)
    return (
        "[Offline Fallback — Ollama not running; showing top grounded excerpts]\n"
        f"{bullets}"
    )
