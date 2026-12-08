# Retrieval evaluation (text + visuals)
29 answerable questions, 1 paper(s). Relevance: 29 page-level (legacy). Values are mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| faiss | 62.1% (45-79) | 79.3% (62-93) | 86.2% (72-97) | 0.727 (0.60-0.86) |
| bm25 | 58.6% (41-76) | 96.6% (90-100) | 100.0% (100-100) | 0.754 (0.64-0.86) |
| hybrid | 82.8% (69-97) | 93.1% (83-100) | 93.1% (83-100) | 0.884 (0.78-0.97) |
| hybrid@0.3 | 75.9% (59-90) | 89.7% (79-100) | 96.6% (90-100) | 0.837 (0.72-0.94) |
| hybrid@0.7 | 82.8% (69-97) | 93.1% (83-100) | 96.6% (90-100) | 0.880 (0.78-0.97) |
| hybrid+rerank | 75.9% (59-90) | 86.2% (72-97) | 93.1% (83-100) | 0.827 (0.71-0.93) |
| faiss+rerank | 75.9% (59-90) | 89.7% (79-100) | 89.7% (79-100) | 0.825 (0.71-0.93) |

Mean retrieval latency per query: faiss 16 ms, bm25 1 ms, hybrid 14 ms, hybrid@0.3 14 ms, hybrid@0.7 14 ms, hybrid+rerank 1066 ms, faiss+rerank 628 ms

## By question type

| Question type | n | faiss Hit@1 | bm25 Hit@1 | hybrid Hit@1 | hybrid@0.3 Hit@1 | hybrid@0.7 Hit@1 | hybrid+rerank Hit@1 | faiss+rerank Hit@1 |
|---|---|---|---|---|---|---|---|---|
| comparative | 3 | 100% | 67% | 100% | 100% | 100% | 100% | 100% |
| conceptual | 4 | 75% | 25% | 75% | 75% | 50% | 50% | 50% |
| factual | 8 | 38% | 62% | 50% | 50% | 62% | 50% | 50% |
| future-work | 1 | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| numerical | 13 | 62% | 62% | 100% | 85% | 100% | 92% | 92% |
