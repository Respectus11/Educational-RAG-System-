"""End-to-end RAGPipeline orchestrating ingestion, hybrid retrieval, reranking, and generation."""

from pathlib import Path

from rag.config import RAGConfig
from rag.embeddings import Embedder, SentenceTransformerEmbedder
from rag.ingestion import chunk_documents, load_documents
from rag.llm import OllamaClient, build_rag_prompt, offline_extractive_answer
from rag.models import RAGResponse, RetrievalTrace
from rag.reranker import CrossEncoderReranker, Reranker
from rag.retrieval import HybridRetriever
from rag.stores import BM25Store, VectorStore


class RAGPipeline:
    """Medium-level RAG orchestrator with dependency injection for easy learning & testing."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm_client: OllamaClient | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(self.config.embedding_model)
        self.reranker: Reranker = reranker or CrossEncoderReranker(self.config.reranker_model)
        self.llm_client: OllamaClient = llm_client or OllamaClient(
            base_url=self.config.ollama_base_url,
            model=self.config.ollama_model,
            timeout_s=self.config.ollama_timeout_s,
            api_base_url=self.config.llm_api_base_url,
            api_key_env=self.config.llm_api_key_env,
            api_model=self.config.llm_api_model,
        )
        self._vector_store: VectorStore | None = None
        self._bm25_store: BM25Store | None = None

    def ingest(self, docs_dir: Path | str) -> int:
        """Load, chunk, embed, and persist both Dense and BM25 indices. Returns chunk count."""
        documents = load_documents(docs_dir)
        if not documents:
            raise ValueError(f"No supported documents (.txt, .md, .pdf) found in {docs_dir}")

        chunks = chunk_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        embeddings = self.embedder.embed_documents([c.text for c in chunks])

        vector_store = VectorStore()
        vector_store.add(chunks, embeddings)
        vector_store.save(self.config.index_dir)

        bm25_store = BM25Store(chunks)

        self._vector_store = vector_store
        self._bm25_store = bm25_store
        return len(chunks)

    def _ensure_loaded(self) -> tuple[VectorStore, BM25Store]:
        if self._vector_store is None:
            self._vector_store = VectorStore.load(self.config.index_dir)
        if self._bm25_store is None:
            self._bm25_store = BM25Store(self._vector_store.chunks)
        return self._vector_store, self._bm25_store

    def query(self, question: str) -> RAGResponse:
        """Run Hybrid Search -> RRF -> Cross-Encoder Reranking -> Grounded Generation."""
        vector_store, bm25_store = self._ensure_loaded()

        retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=vector_store,
            bm25_store=bm25_store,
            dense_top_k=self.config.dense_top_k,
            sparse_top_k=self.config.sparse_top_k,
            rrf_k=self.config.rrf_k,
            rrf_top_k=self.config.rrf_top_k,
        )
        dense_res, sparse_res, rrf_res = retriever.retrieve(question)
        reranked_res = self.reranker.rerank(
            question, rrf_res, top_n=self.config.rerank_top_n
        )

        prompt = build_rag_prompt(question, reranked_res)
        answer, used_ollama = self.llm_client.generate(prompt)
        if not used_ollama:
            answer = offline_extractive_answer(question, reranked_res)

        citations = [item.chunk.citation for item in reranked_res]
        trace = RetrievalTrace(
            query=question,
            dense_results=dense_res,
            sparse_results=sparse_res,
            rrf_results=rrf_res,
            reranked_results=reranked_res,
        )
        return RAGResponse(
            query=question,
            answer=answer,
            prompt=prompt,
            used_ollama=used_ollama,
            citations=citations,
            trace=trace,
        )
