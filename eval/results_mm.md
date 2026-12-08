# Retrieval evaluation (text + visuals)
29 answerable questions, 1 paper(s). Passage-level relevance. Values are mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| faiss | 62.1% (45-79) | 79.3% (62-93) | 86.2% (72-97) | 0.727 (0.60-0.86) |
| bm25 | 58.6% (41-76) | 96.6% (90-100) | 100.0% (100-100) | 0.754 (0.64-0.86) |
| hybrid | 82.8% (69-97) | 93.1% (83-100) | 93.1% (83-100) | 0.884 (0.78-0.97) |

## By question type

| Question type | n | faiss Hit@1 | bm25 Hit@1 | hybrid Hit@1 |
|---|---|---|---|---|
| comparative | 3 | 100% | 67% | 100% |
| conceptual | 4 | 75% | 25% | 75% |
| factual | 8 | 38% | 62% | 50% |
| future-work | 1 | 100% | 100% | 100% |
| numerical | 13 | 62% | 62% | 100% |
