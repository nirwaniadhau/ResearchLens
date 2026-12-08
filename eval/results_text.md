# Retrieval evaluation (text-only)
29 answerable questions, 1 paper(s). Passage-level relevance. Values are mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| faiss | 69.0% (52-86) | 79.3% (62-93) | 93.1% (83-100) | 0.787 (0.66-0.90) |
| bm25 | 65.5% (48-83) | 96.6% (90-100) | 96.6% (90-100) | 0.787 (0.68-0.89) |
| hybrid | 82.8% (69-97) | 89.7% (76-100) | 93.1% (83-100) | 0.882 (0.78-0.97) |

## By question type

| Question type | n | faiss Hit@1 | bm25 Hit@1 | hybrid Hit@1 |
|---|---|---|---|---|
| comparative | 3 | 100% | 33% | 67% |
| conceptual | 4 | 75% | 25% | 50% |
| factual | 8 | 50% | 62% | 75% |
| future-work | 1 | 100% | 100% | 100% |
| numerical | 13 | 69% | 85% | 100% |
