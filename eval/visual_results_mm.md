# Retrieval evaluation (text + visuals)
9 answerable questions, 1 paper(s). Relevance: 9 fact-level (figure-only facts). Values are mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| faiss | 33.3% (11-67) | 66.7% (33-89) | 88.9% (67-100) | 0.542 (0.33-0.77) |
| bm25 | 22.2% (0-56) | 44.4% (11-78) | 55.6% (22-89) | 0.343 (0.12-0.59) |
| hybrid | 22.2% (0-56) | 55.6% (22-89) | 66.7% (33-89) | 0.431 (0.24-0.65) |

## By question type

| Question type | n | faiss Hit@1 | bm25 Hit@1 | hybrid Hit@1 |
|---|---|---|---|---|
| visual | 9 | 33% | 22% | 22% |
