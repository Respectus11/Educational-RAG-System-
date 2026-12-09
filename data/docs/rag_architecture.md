# Retrieval-Augmented Generation (RAG) Architecture

Retrieval-Augmented Generation (RAG) grounds a Large Language Model (LLM) in external, verifiable knowledge at query time instead of relying solely on the model's parametric memory.

## Naive RAG vs. Medium-Level RAG

A naive RAG pipeline embeds documents into fixed-size chunks, runs a single vector similarity search, and stuffs the top-k results into a prompt. While simple, naive RAG suffers from three common failure modes:

1. **Exact-match blind spots**: Dense embeddings compress meaning into a fixed vector (for example, 384 dimensions). They can struggle with exact product codes, acronyms like `BM25Okapi` or `RRF`, error codes like `ERR_CONNECTION_REFUSED`, or rare proper nouns.
2. **Broken context boundaries**: Naive character slicing can split a sentence or a Markdown section mid-thought, stripping away the subject or qualifier.
3. **Bi-encoder precision ceiling**: Bi-encoders embed the query and each document independently. Because there is no token-level cross-attention between query and passage, subtle relevance distinctions are lost.

A medium-level RAG system addresses these weaknesses with structure-aware chunking, hybrid retrieval (combining dense vectors and sparse BM25), Reciprocal Rank Fusion (RRF), and a Cross-Encoder reranker.

## Grounded Generation and Citations

To reduce hallucinations, the system prompt should instruct the LLM to:
- Answer **only** using the provided context passages.
- Cite every factual claim using explicit passage identifiers such as `[source#chunk_index]`.
- State clearly when the retrieved context does not contain enough information to answer the question.
