# Retrieval evaluation (text + visuals)
23 answerable questions, 4 paper(s). Relevance: 23 passage-level (evidence quote). Values are mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| faiss | 56.5% (35-74) | 73.9% (57-91) | 78.3% (61-96) | 0.661 (0.50-0.82) |
| bm25 | 69.6% (52-87) | 82.6% (65-96) | 95.7% (87-100) | 0.792 (0.66-0.92) |
| hybrid | 69.6% (52-87) | 82.6% (65-96) | 82.6% (65-96) | 0.778 (0.63-0.91) |
| hybrid@0.3 | 65.2% (48-83) | 82.6% (65-96) | 82.6% (65-96) | 0.732 (0.57-0.88) |
| hybrid@0.7 | 65.2% (48-83) | 82.6% (65-96) | 91.3% (78-100) | 0.765 (0.63-0.89) |
| hybrid+rerank | 69.6% (52-87) | 91.3% (78-100) | 91.3% (78-100) | 0.800 (0.67-0.92) |
| faiss+rerank | 65.2% (43-83) | 82.6% (65-96) | 82.6% (65-96) | 0.739 (0.57-0.89) |

Mean retrieval latency per query: faiss 16 ms, bm25 1 ms, hybrid 15 ms, hybrid@0.3 14 ms, hybrid@0.7 15 ms, hybrid+rerank 1077 ms, faiss+rerank 595 ms

## By question type

| Question type | n | faiss Hit@1 | bm25 Hit@1 | hybrid Hit@1 | hybrid@0.3 Hit@1 | hybrid@0.7 Hit@1 | hybrid+rerank Hit@1 | faiss+rerank Hit@1 |
|---|---|---|---|---|---|---|---|---|
| comparison | 8 | 50% | 62% | 75% | 75% | 62% | 75% | 75% |
| conceptual | 5 | 80% | 80% | 80% | 80% | 80% | 40% | 40% |
| method | 6 | 17% | 67% | 33% | 17% | 50% | 67% | 50% |
| numerical | 4 | 100% | 75% | 100% | 100% | 75% | 100% | 100% |
