# Retrieval evaluation (text-only)
23 answerable questions, 4 paper(s). Relevance: 23 passage-level (evidence quote). Values are mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| faiss | 60.9% (43-83) | 73.9% (57-91) | 82.6% (65-96) | 0.696 (0.53-0.86) |
| bm25 | 69.6% (52-87) | 82.6% (65-96) | 95.7% (87-100) | 0.792 (0.66-0.92) |
| hybrid | 73.9% (57-91) | 82.6% (65-96) | 82.6% (65-96) | 0.807 (0.66-0.93) |
| hybrid+rerank | 78.3% (61-96) | 91.3% (78-100) | 91.3% (78-100) | 0.845 (0.71-0.96) |

Mean retrieval latency per query: faiss 17 ms, bm25 1 ms, hybrid 16 ms, hybrid+rerank 1022 ms

## By question type

| Question type | n | faiss Hit@1 | bm25 Hit@1 | hybrid Hit@1 | hybrid+rerank Hit@1 |
|---|---|---|---|---|---|
| comparison | 8 | 62% | 75% | 88% | 100% |
| conceptual | 5 | 80% | 80% | 80% | 40% |
| method | 6 | 17% | 50% | 33% | 67% |
| numerical | 4 | 100% | 75% | 100% | 100% |
