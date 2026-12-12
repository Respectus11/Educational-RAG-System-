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
    """Minimal HTTP client for local Ollama generation with offline fallback."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def generate(self, prompt: str) -> tuple[str, bool]:
        """Return (answer_text, used_ollama). Falls back to None-style signal on error."""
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
        return "", False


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
