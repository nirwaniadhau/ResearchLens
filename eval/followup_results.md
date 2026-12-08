# Follow-up retrieval (hybrid, rewrite model: openai/gpt-oss-120b)
9 multi-turn cases. Mean (95% bootstrap CI).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| question_only | 55.6% (22-89) | 55.6% (22-89) | 66.7% (33-100) | 0.578 (0.27-0.89) |
| concat_history | 44.4% (11-78) | 66.7% (33-100) | 77.8% (44-100) | 0.546 (0.28-0.81) |
| rewritten | 55.6% (22-89) | 66.7% (33-100) | 66.7% (33-100) | 0.611 (0.33-0.89) |

## By case type

| Case type | n | question_only Hit@1 | concat_history Hit@1 | rewritten Hit@1 |
|---|---|---|---|---|
| follow_up | 7 | 43% | 43% | 43% |
| topic_switch | 2 | 100% | 50% | 100% |

## Rewrites

| Follow-up | Rewritten query |
|---|---|
| What image size does it take as input? | What input image size does EfficientNetV2‑S use for steganalysis in the paper? |
| Why were the last two so much worse? | Why did the PVD and DCT steganalysis classes achieve significantly lower F1 scores compared to the other steganalysis classes? |
| Which words does it throw away? | Which words are discarded by Tesseract OCR (via pytesseract) in the framework? |
| What are the weights? | What are the weights of the regex, NLP, and OCR components in the unified confidence score? |
| With what algorithm, and where is the key kept? | What encryption algorithm is used to protect the generated report and where is the encryption key stored? |
| Which test is that? | What statistical test is used as the additional check for detecting LSB hidden data in the paper? |
| Can those results be generalised? | Can the results of the visible-information experiment, which was run on a small sample of representative image categories, be generalised? |
| What accuracy did the five-class steganalysis task reach? | What accuracy did the five-class steganalysis task reach? |
| What does PSM 11 do? | What does PSM 11 do? |
