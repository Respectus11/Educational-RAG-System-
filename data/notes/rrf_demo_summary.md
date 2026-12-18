# Agent Note

**Request:** Save a summary of what we just discussed to rrf_demo_summary.md


## Conversation Summary
### Turn 1: What documents are in the knowledge base, and why does RAG use Reciprocal Rank Fusion?
[Offline Agent] (Sources: rag_architecture.md#3, hybrid_search_and_rrf.md#0, hybrid_search_and_rrf.md#3)

Documents directory: data\docs
Files on disk: hybrid_search_and_rrf.md, rag_architecture.md, reranking_and_chunking.md
Indexed sources (14 total chunks): hybrid_search_and_rrf.md (5 chunks), rag_architecture.md (5 chunks), reranking_and_chunking.md (4 chunks)

Top 3 reranked passages for 'What documents are in the knowledge base, and why does RAG use Reciprocal Rank Fusion?':

[rag_architecture.md#3] (rerank_score=2.8712): no token-level cross-attention between query and passage, subtle relevance distinctions are lost. A medium-level RAG system addresses these weaknesses with structure-aware chunking, hybrid retrieval (combining dense vectors and sparse BM25), Reciprocal Rank Fusion (RRF), and a Cross-Encoder reranker. ## Grounded Generation and Citations

[hybrid_search_and_rrf.md#0] (rerank_score=2.2892): # Hybrid Search and Reciprocal Rank Fusion (RRF) Hybrid search combines **dense vector retrieval** (semantic similarity) with **sparse lexical retrieval** (keyword matching) so a RAG system captures both paraphrases and exact terms. ## Dense Retrieval (Semantic) A bi-encoder model such as `all-MiniLM-L6-v2` maps text into a 384-dimensional dense vector. When vectors are L2-normalized to unit length, cosine similarity simplifies to a dot product: $$\text{sim}(q, d) = q \cdot d$$

[hybrid_search_and_rrf.md#3] (rerank_score=1.7004): identifiers, function names, acronyms, and rare keywords. ## Why Reciprocal Rank Fusion (RRF)? Dense cosine similarity lies in `[-1, 1]`, while BM25 scores are unbounded positive floats (e.g., `0.0` to `25.0+`). Adding raw scores directly is unstable because whichever retriever has larger scale dominates. Reciprocal Rank Fusion (Cormack et al., 2009) ignores raw score magnitudes and fuses **ranks** instead: $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

### Turn 2: Calculate the RRF score for rank 1 with k=60
[Offline Agent] (Sources: hybrid_search_and_rrf.md#4, hybrid_search_and_rrf.md#3)

1 / (60 + 1) = 0.016393

Top 2 reranked passages for 'Calculate the RRF score for rank 1 with k=60':

[hybrid_search_and_rrf.md#4] (rerank_score=6.4037): and fuses **ranks** instead: $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$ Here `rank_r(d)` is the 1-based position of document `d` in retriever `r`, and `k = 60` is a smoothing constant. A smoothing constant of `k = 60` prevents a single #1 rank from overwhelmingly dominating documents that rank #2 or #3 across *both* dense and sparse retrievers.

[hybrid_search_and_rrf.md#3] (rerank_score=-0.5158): identifiers, function names, acronyms, and rare keywords. ## Why Reciprocal Rank Fusion (RRF)? Dense cosine similarity lies in `[-1, 1]`, while BM25 scores are unbounded positive floats (e.g., `0.0` to `25.0+`). Adding raw scores directly is unstable because whichever retriever has larger scale dominates. Reciprocal Rank Fusion (Cormack et al., 2009) ignores raw score magnitudes and fuses **ranks** instead: $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$
