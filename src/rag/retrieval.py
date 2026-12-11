"""Hybrid retrieval combining Dense Vector Search + Sparse BM25 via RRF."""

from rag.embeddings import Embedder
from rag.models import Chunk, ScoredChunk
from rag.stores import BM25Store, VectorStore


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredChunk]],
    k: int = 60,
    top_k: int = 12,
) -> list[ScoredChunk]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Formula: RRF(d) = sum(1 / (k + rank_i(d))) across all lists where d appears.
    Using ranks instead of raw scores avoids needing score normalization between
    cosine similarity [-1, 1] and unbounded BM25 scores.
    """
    rrf_scores: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}

    for result_list in ranked_lists:
        for item in result_list:
            cid = item.chunk.chunk_id
            chunk_by_id[cid] = item.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + item.rank)

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    return [
        ScoredChunk(chunk=chunk_by_id[cid], score=rrf_scores[cid], rank=rank)
        for rank, cid in enumerate(sorted_ids, start=1)
    ]


class HybridRetriever:
    """Runs Dense + BM25 retrieval in parallel and fuses candidates with RRF."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        dense_top_k: int = 10,
        sparse_top_k: int = 10,
        rrf_k: int = 60,
        rrf_top_k: int = 12,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rrf_k = rrf_k
        self.rrf_top_k = rrf_top_k

    def retrieve(
        self, query: str
    ) -> tuple[list[ScoredChunk], list[ScoredChunk], list[ScoredChunk]]:
        """Return (dense_results, sparse_results, rrf_fused_results) for inspection."""
        query_vec = self.embedder.embed_query(query)
        dense_results = self.vector_store.search(query_vec, top_k=self.dense_top_k)
        sparse_results = self.bm25_store.search(query, top_k=self.sparse_top_k)
        rrf_results = reciprocal_rank_fusion(
            [dense_results, sparse_results],
            k=self.rrf_k,
            top_k=self.rrf_top_k,
        )
        return dense_results, sparse_results, rrf_results
