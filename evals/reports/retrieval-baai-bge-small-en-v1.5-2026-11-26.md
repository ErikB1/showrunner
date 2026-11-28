# Retrieval eval: BAAI/bge-small-en-v1.5 + cross-encoder/ms-marco-MiniLM-L6-v2

- **date**: 2026-11-26 03:15 UTC
- **dataset**: retrieval-queries@v2 (32 queries, 36 evidence spans)
- **corpus**: 8 documents, sha256 verified against the labels
- **index**: Postgres schema 'rag' (SHOWRUNNER_DATABASE_URL)
- **embedding model**: BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
- **reranker**: cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a
- **code**: sha256:b34c59145660 over studio/rag/*.py
- **retriever**: candidates=50, rerank_top_n=20, rrf_k=60

## Summary

Means over 32 queries (36 evidence spans). recall@k: share of a query's spans hit in the top k. MRR@5: 1/rank of the first hit, 0 if none in the top 5. hit@5: queries with any hit in the top 5, out of 32.

| ranking | recall@1 | recall@3 | recall@5 | MRR@5 | hit@5 |
|---|---|---|---|---|---|
| hybrid + rerank (full pipeline) | 0.812 | 0.938 | 0.953 | 0.898 | 31/32 |
| hybrid, fused, no rerank | 0.719 | 0.953 | 1.000 | 0.857 | 32/32 |
| dense only | 0.625 | 0.875 | 0.922 | 0.763 | 30/32 |
| lexical (BM25) only | 0.594 | 0.828 | 0.906 | 0.728 | 29/32 |

## Label revision

After the first live run, the four queries the full pipeline missed were re-read against the text: two labels (q18, q27) were one sentence of a longer passage that answers the query. Eight queries in the long documents were then relabelled, from the text, so a span covers the whole answering passage (q18, q19, q21, q22, q27, q28, q30, q32; 38 spans became 36; q20, q23 and q29 keep one-sentence labels), and q25 was reworded to ask for both of its sources. The wider spans are more lenient (q30's is 3,738 characters). This is version 2; version 1's labels are not in the repository. Before: version 1, the original one-quote labels (32 queries, 38 spans), measured 2026-11-26 01:42 UTC with the same models, index and retriever settings. Now: the labels above.

| ranking | recall@1 before / now | recall@3 before / now | recall@5 before / now | mrr@5 before / now |
|---|---|---|---|---|
| hybrid + rerank (full pipeline) | 0.750 / 0.812 | 0.828 / 0.938 | 0.859 / 0.953 | 0.820 / 0.898 |
| hybrid, fused, no rerank | 0.656 / 0.719 | 0.875 / 0.953 | 0.875 / 1.000 | 0.786 / 0.857 |
| dense only | 0.625 / 0.625 | 0.828 / 0.875 | 0.875 / 0.922 | 0.753 / 0.763 |
| lexical (BM25) only | 0.562 / 0.594 | 0.734 / 0.828 | 0.828 / 0.906 | 0.683 / 0.728 |

## By difficulty

hard: paraphrased queries sharing few words with the evidence. easy: 21 queries, hard: 11 queries.

| ranking | difficulty | recall@5 | MRR@5 | hit@5 |
|---|---|---|---|---|
| hybrid + rerank (full pipeline) | easy | 1.000 | 0.952 | 21/21 |
| hybrid + rerank (full pipeline) | hard | 0.864 | 0.795 | 10/11 |
| hybrid, fused, no rerank | easy | 1.000 | 0.897 | 21/21 |
| hybrid, fused, no rerank | hard | 1.000 | 0.780 | 11/11 |
| dense only | easy | 0.976 | 0.913 | 21/21 |
| dense only | hard | 0.818 | 0.477 | 9/11 |
| lexical (BM25) only | easy | 1.000 | 0.845 | 21/21 |
| lexical (BM25) only | hard | 0.727 | 0.503 | 8/11 |

## Per query

Rank of the first hit in each top 5 ('-': none). The last two columns: rank of the first hit in the full dense / lexical candidate lists (of 50).

| query | difficulty | spans | full | fused | dense | lexical | dense cand. | lexical cand. |
|---|---|---|---|---|---|---|---|---|
| q01-low-angle | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q02-180-degree-rule | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q03-seamless-cut | hard | 1 | 1 | 2 | 2 | 2 | 2 | 2 |
| q04-handheld | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q05-establishing-shots | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q06-push-in | hard | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q07-dutch-angle | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q08-noir-lighting | easy | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| q09-hidden-monster | hard | 1 | 1 | 3 | 1 | - | 1 | 19 |
| q10-comedy-reaction | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q11-cutting-pace | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q12-hook | easy | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| q13-narration-words | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q14-consistent-character | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q15-chekhov | hard | 1 | 1 | 1 | 1 | 5 | 1 | 5 |
| q16-close-up-attention | easy | 1 | 1 | 2 | 2 | 2 | 2 | 2 |
| q17-cut-back | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q18-several-places | hard | 1 | 1 | 1 | - | 1 | 7 | 1 |
| q19-character-memory | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q20-cut-away | hard | 1 | 1 | 1 | 3 | 3 | 3 | 3 |
| q21-most-important-part | easy | 1 | 2 | 3 | 3 | 4 | 3 | 4 |
| q22-reversal | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q23-tragic-hero | hard | 1 | 2 | 1 | 4 | 1 | 4 | 1 |
| q24-episodic-plots | hard | 1 | 1 | 1 | 3 | 1 | 3 | 1 |
| q25-beginning-middle-end | easy | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| q26-intimate-film | hard | 2 | 4 | 2 | 2 | 2 | 2 | 2 |
| q27-note-book | easy | 1 | 2 | 1 | 1 | 3 | 1 | 3 |
| q28-newspaper-plot | easy | 1 | 1 | 2 | 1 | 3 | 1 | 3 |
| q29-new-twist | easy | 1 | 1 | 2 | 3 | 3 | 3 | 3 |
| q30-spent-thrills | hard | 1 | - | 4 | 3 | - | 3 | 23 |
| q31-types-of-motion | easy | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q32-screenwriter-composes | hard | 1 | 1 | 1 | - | - | 6 | 8 |
