"""Cross-Encoder reranking for high-precision second-stage passage scoring."""

from typing import Protocol

from rag.models import ScoredChunk


class Reranker(Protocol):
    """Protocol for second-stage rerankers (allows clean mocking in tests)."""

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int = 4) -> list[ScoredChunk]: ...


class CrossEncoderReranker:
    """Jointly scores (query, passage) pairs using a HuggingFace Cross-Encoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_n: int = 4
    ) -> list[ScoredChunk]:
        """Score candidates jointly with query and return top_n sorted by relevance."""
        if not candidates:
            return []

        model = self._get_model()
        pairs = [(query, c.chunk.text) for c in candidates]
        logits = model.predict(pairs, show_progress_bar=False)

        scored = [
            (candidate, float(score))
            for candidate, score in zip(candidates, logits, strict=True)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)

        return [
            ScoredChunk(
                chunk=candidate.chunk,
                score=score,
                rank=new_rank,
                previous_rank=candidate.rank,
            )
            for new_rank, (candidate, score) in enumerate(scored[:top_n], start=1)
        ]
