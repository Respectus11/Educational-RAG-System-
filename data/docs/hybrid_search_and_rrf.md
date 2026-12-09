# Hybrid Search and Reciprocal Rank Fusion (RRF)

Hybrid search combines **dense vector retrieval** (semantic similarity) with **sparse lexical retrieval** (keyword matching) so a RAG system captures both paraphrases and exact terms.

## Dense Retrieval (Semantic)

A bi-encoder model such as `all-MiniLM-L6-v2` maps text into a 384-dimensional dense vector. When vectors are L2-normalized to unit length, cosine similarity simplifies to a dot product:

$$\text{sim}(q, d) = q \cdot d$$

Dense search excels when the user phrases a question differently from the source text (for example, searching "how to stop model lying" and matching a passage about "reducing hallucinations").

## Sparse Retrieval (BM25)

`BM25Okapi` scores documents based on term frequency (TF), inverse document frequency (IDF), and document length normalization. Unlike TF-IDF, BM25 saturates term frequency so repeating a word 50 times does not linearly inflate the score. BM25 excels at exact identifiers, function names, acronyms, and rare keywords.

## Why Reciprocal Rank Fusion (RRF)?

Dense cosine similarity lies in `[-1, 1]`, while BM25 scores are unbounded positive floats (e.g., `0.0` to `25.0+`). Adding raw scores directly is unstable because whichever retriever has larger scale dominates.

Reciprocal Rank Fusion (Cormack et al., 2009) ignores raw score magnitudes and fuses **ranks** instead:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

Here `rank_r(d)` is the 1-based position of document `d` in retriever `r`, and `k = 60` is a smoothing constant. A smoothing constant of `k = 60` prevents a single #1 rank from overwhelmingly dominating documents that rank #2 or #3 across *both* dense and sparse retrievers.
