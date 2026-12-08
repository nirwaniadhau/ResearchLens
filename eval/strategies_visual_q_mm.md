# Retrieval evaluation (text + visuals)
9 answerable questions, 1 paper(s). Relevance: 9 fact-level (figure-only facts). Values are mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| faiss | 33.3% (11-67) | 66.7% (33-89) | 88.9% (67-100) | 0.542 (0.33-0.77) |
| bm25 | 22.2% (0-56) | 44.4% (11-78) | 55.6% (22-89) | 0.343 (0.12-0.59) |
| hybrid | 22.2% (0-56) | 55.6% (22-89) | 66.7% (33-89) | 0.431 (0.24-0.65) |
| hybrid@0.3 | 33.3% (11-67) | 55.6% (22-89) | 77.8% (44-100) | 0.519 (0.31-0.76) |
| hybrid@0.7 | 22.2% (0-56) | 55.6% (22-89) | 66.7% (33-89) | 0.361 (0.14-0.62) |
| hybrid+rerank | 44.4% (11-78) | 88.9% (67-100) | 100.0% (100-100) | 0.652 (0.45-0.87) |
| faiss+rerank | 44.4% (11-78) | 88.9% (67-100) | 100.0% (100-100) | 0.670 (0.47-0.87) |

Mean retrieval latency per query: faiss 18 ms, bm25 1 ms, hybrid 15 ms, hybrid@0.3 14 ms, hybrid@0.7 14 ms, hybrid+rerank 928 ms, faiss+rerank 622 ms

## By question type

| Question type | n | faiss Hit@1 | bm25 Hit@1 | hybrid Hit@1 | hybrid@0.3 Hit@1 | hybrid@0.7 Hit@1 | hybrid+rerank Hit@1 | faiss+rerank Hit@1 |
|---|---|---|---|---|---|---|---|---|
| visual | 9 | 33% | 22% | 22% | 33% | 22% | 44% | 44% |
