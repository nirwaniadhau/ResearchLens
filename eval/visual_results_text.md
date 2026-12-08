# Retrieval evaluation (text-only)
9 answerable questions, 1 paper(s). Relevance: 9 fact-level (figure-only facts). Values are mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| faiss | 22.2% (0-56) | 55.6% (22-89) | 66.7% (33-100) | 0.374 (0.14-0.65) |
| bm25 | 11.1% (0-33) | 33.3% (0-67) | 44.4% (11-78) | 0.207 (0.04-0.44) |
| hybrid | 0.0% (0-0) | 33.3% (0-67) | 55.6% (22-89) | 0.222 (0.10-0.35) |

## By question type

| Question type | n | faiss Hit@1 | bm25 Hit@1 | hybrid Hit@1 |
|---|---|---|---|---|
| visual | 9 | 22% | 11% | 0% |
