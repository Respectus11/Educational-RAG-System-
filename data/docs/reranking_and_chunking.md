# Cross-Encoder Reranking and Chunking Strategy

## Bi-Encoder vs. Cross-Encoder

Retrieval uses a **two-stage pipeline** to balance speed and accuracy:

1. **Stage 1 — Fast Candidate Retrieval (Bi-Encoder + BM25)**:
   Document embeddings are precomputed offline at ingestion time. At query time, we only embed the query once and perform a fast dot product + BM25 lookup to gather the top 10–20 candidates.
2. **Stage 2 — High-Precision Reranking (Cross-Encoder)**:
   A Cross-Encoder such as `cross-encoder/ms-marco-MiniLM-L-6-v2` concatenates `[CLS] query [SEP] passage [SEP]` and runs full self-attention across *both* texts simultaneously. Because every query token attends to every passage token, Cross-Encoders are dramatically more accurate at judging relevance—at the cost of being too slow to run over an entire corpus.

Running a Cross-Encoder on only the top 10–15 RRF candidates gives near-optimal precision in tens of milliseconds on CPU.

## Structure-Aware Recursive Chunking

Good chunking preserves semantic coherence:
- Split preferentially on natural boundaries in priority order: double newlines (`\n\n`), single newlines (`\n`), sentence endings (`. `), and finally spaces (` `).
- Use **chunk overlap** (for example, 100 characters on a 500-character chunk) so facts spanning a boundary are not severed.
- Attach metadata (`source`, `chunk_index`, `char_start`, `char_end`) to every chunk so citations remain traceable back to the original file.
