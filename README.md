# 🔬 ResearchLens — Multimodal Research Paper Assistant

**Understand research papers through intelligent conversations.**

A multimodal Retrieval-Augmented Generation (RAG) application that combines document parsing, visual understanding, semantic search, and keyword retrieval to make research papers easier to explore.

[🚀 Live Demo](https://researchlens-kitf3mbd3e5ufbspadjvjg.streamlit.app/) · [GitHub Repository](https://github.com/nirwaniadhau/ResearchLens)

---

## 📌 Overview

ResearchLens is an AI-powered research paper assistant that allows users to upload academic PDFs and interact with their contents through natural-language conversations.

Traditional PDF readers primarily provide text search, making it difficult to understand complex research papers containing technical explanations, tables, charts, graphs, and diagrams.

ResearchLens addresses this challenge through a **multimodal RAG architecture** that processes both textual and visual information before making it available for retrieval and question answering.

Users can upload a research paper, ask questions about its methodology, findings, contributions, and technical details, and receive context-aware answers with relevant page references.

## ✨ Key Features

### 📄 1. Multimodal PDF Processing

- Parses research papers using LlamaCloud.
- Extracts page-level text and Markdown content.
- Uses PyMuPDF to detect images and vector drawings.
- Analyses only pages that contain real figures, diagrams or tables (not every page that has a header rule).
- Uses vision models through a provider chain (Gemini, then Groq vision, then text-only), with a per-page disk cache, rate-limit throttling and retry/back-off that honours the API's own retry hints.
- Reports which pages failed visual analysis instead of hiding it; the web app shows a warning and the evaluation refuses to cache an incomplete "multimodal" index.
- Combines extracted text and visual descriptions into structured documents.

### 🧩 2. Intelligent Document Chunking

- Uses RecursiveCharacterTextSplitter.
- Creates overlapping chunks to preserve contextual continuity.
- Maintains page-level metadata for source references.
- Prepares structured documents for embedding and retrieval.

### 🔍 3. Hybrid Information Retrieval

ResearchLens combines semantic and keyword-based retrieval to identify relevant information from research papers.

**Semantic Search — FAISS**

- Generates dense vector embeddings using Sentence Transformers.
- Uses `all-MiniLM-L6-v2`.
- Retrieves semantically related document chunks.

**Keyword Search — BM25**

- Retrieves documents based on keyword relevance.
- Helps identify exact technical terms, names, and numerical references.

**Hybrid Retrieval**

- Combines FAISS and BM25 using LangChain's EnsembleRetriever.
- Uses weighted retrieval to leverage both semantic and lexical matching.

### 🤖 4. Conversational Question Answering

- Uses retrieved document context to generate answers.
- Integrates Groq for LLM-based response generation.
- Supports conversational follow-up questions using chat history.
- Provides relevant page references.
- Uses a context-grounded prompt to reduce unsupported answers.

### 💻 5. Interactive Web Interface

- Built using Streamlit.
- Supports PDF uploads.
- Displays document processing status.
- Provides a conversational chat interface.
- Includes suggested questions and chat history.

---

## 🏗️ System Architecture

ResearchLens follows a multimodal Retrieval-Augmented Generation architecture with separate ingestion, retrieval, and generation stages.

```mermaid
flowchart TD
    A[PDF Upload] --> B[LlamaCloud Parser]
    A --> C[PyMuPDF]

    B --> D[Extracted Text / Markdown]
    C --> E[Image and Drawing Detection]
    E --> F[Gemini Vision Analysis]

    D --> G[Combine Text and Visual Information]
    F --> G

    G --> H[Document Chunking]
    H --> I[Sentence Transformer Embeddings]

    I --> J[FAISS Vector Store]
    H --> K[BM25 Retriever]

    J --> L[Hybrid Retrieval]
    K --> L

    M[User Query] --> L
    L --> N[Relevant Document Context]
    N --> O[Groq LLM]
    O --> P[Contextual Answer with Page References]
```

## ⚙️ How It Works

### 1. Document Ingestion

When a user uploads a PDF:

1. LlamaCloud parses the document and extracts page-level Markdown.
2. PyMuPDF identifies images and vector drawings.
3. Gemini analyzes meaningful visual content.
4. Extracted text and visual descriptions are combined into structured documents.

### 2. Document Preparation

1. Documents are split into overlapping chunks.
2. Page metadata is preserved.
3. Sentence Transformers generates dense embeddings.
4. The resulting documents are indexed in FAISS.
5. BM25 builds a keyword-based retrieval index.

### 3. Hybrid Retrieval

When a user asks a question:

1. FAISS retrieves semantically relevant chunks.
2. BM25 retrieves keyword-relevant chunks.
3. LangChain's EnsembleRetriever combines the results.
4. Optionally, a cross-encoder reorders a wider candidate pool and the best three are kept (sidebar toggle, `--rerank`, or `RERANK=1`; off by default, about one second slower).
5. Relevant document context is passed to the generation pipeline.

### 4. Answer Generation

1. Follow-up questions are rewritten into a standalone retrieval query (e.g. "What are the weights?" becomes "What are the weights in the unified confidence score?"); the original question and recent history are still given to the LLM when answering.
2. Retrieved document chunks are formatted into the prompt.
3. Groq generates a response using the provided research-paper context.
4. The answer includes relevant page references.

---

## 🛠️ Technology Stack

| Category             | Technology                |
| -------------------- | ------------------------- |
| Programming Language | Python                    |
| Frontend             | Streamlit                 |
| PDF Parsing          | LlamaCloud                |
| Visual Processing    | PyMuPDF                   |
| Vision Model         | Google Gemini             |
| Embedding Model      | Sentence Transformers     |
| Embedding Model Name | all-MiniLM-L6-v2          |
| Vector Database      | FAISS                     |
| Keyword Retrieval    | BM25                      |
| RAG Orchestration    | LangChain                 |
| LLM Inference        | Groq                      |
| Deployment           | Streamlit Community Cloud |

---

## 📊 Retrieval Evaluation

ResearchLens ships an evaluation harness for comparing retrieval strategies. Three evaluations were run, each with a different purpose and a different notion of "relevant", so their numbers should **not** be compared with each other.

### 1. Development paper (page-level, 29 questions)

Questions written for a single 10-page paper (`data/papers/sample_paper_dlp.pdf`); a result counts as relevant if it comes from the right **page**. This is where the strategies were first tried, so treat it as a development set.

| Retrieval Strategy   |  Recall\@1 | Recall\@3 |
| -------------------- | ---------: | --------: |
| FAISS                |     62.07% |    93.10% |
| BM25                 |     58.62% |    89.66% |
| **Hybrid Retrieval** | **79.31%** |  **100%** |

### 2. Held-out papers (passage-level, 23 questions)

23 answerable questions on four other papers (BERT, ViT, TabNet, a machine-learning survey), none of which the settings were tuned on, plus 4 unanswerable questions. Every question was drafted with an LLM and then reviewed by hand (about half of the drafts were dropped or rewritten: reference-list entries, table markup, questions that did not stand alone). A retrieved chunk is relevant only if it contains the question's verbatim evidence quote, which is stricter than page-level scoring. Values are mean (95% bootstrap CI), with text and figure descriptions both indexed.

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR | Latency/query |
|---|---|---|---|---|---|
| FAISS | 56.5% (35-74) | 73.9% (57-91) | 78.3% (61-96) | 0.661 (0.50-0.82) | 16 ms |
| BM25 | 69.6% (52-87) | 82.6% (65-96) | 95.7% (87-100) | 0.792 (0.66-0.92) | 1 ms |
| Hybrid | 69.6% (52-87) | 82.6% (65-96) | 82.6% (65-96) | 0.778 (0.63-0.91) | 15 ms |
| Hybrid + rerank | 69.6% (52-87) | 91.3% (78-100) | 91.3% (78-100) | 0.800 (0.67-0.92) | 1077 ms |

Paired differences over the same 23 questions (full tables from `compare_runs`):

- **Hybrid vs BM25:** no measurable gain. Hit@1 and Hit@3 are identical; Hit@5 is lower for hybrid (-0.13, CI -0.26 to +0.00).
- **Reranker vs hybrid:** Hit@1 unchanged, Hit@3/Hit@5 +0.087 (CI +0.00 to +0.22), MRR +0.02 (CI -0.09 to +0.14). Not distinguishable from no effect.
- **Visual descriptions vs text-only:** slightly negative on these text-style questions (MRR -0.03, CI -0.09 to +0.00), as extra figure chunks compete with text chunks.

### 3. Figure-only questions (fact-level, 9 questions)

`eval/visual_questions.json` asks about facts that appear only in figures. Visual descriptions made 3 of the 9 facts retrievable that the PDF parser had missed. On this set the cross-encoder reranker improved MRR by +0.22 (paired 95% CI +0.09 to +0.37).

### Running the evaluation

Relevance is judged at **passage level**: each question stores a verbatim `evidence` quote, and a retrieved chunk counts only if it contains that quote (robust to chunk-size changes).

```
# 1. Draft questions for a new paper, then review/edit them by hand
python -m app.evaluation.generate_questions --paper data/papers/<paper>.pdf --n 12 --out eval/draft_<paper>.json

# 2. Review drafts (keep / edit / drop, add unanswerable ones); kept questions go into eval/dataset.json
python -m app.evaluation.review_drafts eval/draft_<paper>.json

# 3. Run
python -m app.evaluation.run_eval --dataset eval/dataset.json --papers-dir data/papers

# Ablation without visual analysis (no Gemini needed)
python -m app.evaluation.run_eval --no-visuals
```

### Comparing retrieval strategies (hybrid weights, reranking)

Strategies are chosen by name: `faiss`, `bm25`, `hybrid`, `hybrid@0.3` (BM25 weight 0.3), and a `+rerank` suffix that lets a cross-encoder (`RERANKER_MODEL`, default `cross-encoder/ms-marco-MiniLM-L-6-v2`) reorder the candidates.

```
python -m app.evaluation.run_eval --strategies faiss hybrid hybrid@0.3 hybrid@0.7 hybrid+rerank faiss+rerank --out eval/strategies
python -m app.evaluation.compare_runs eval/strategies_mm.json eval/strategies_mm.json --strategy hybrid --candidate-strategy hybrid+rerank
```

The report includes mean retrieval latency per query, since reranking trades speed for ranking quality. Evaluate on both the text questions and `eval/visual_questions.json`, and only adopt a setting that does not hurt either.

### Do the visuals help? (figure-only questions)

`eval/visual_questions.json` asks about facts that appear **only in figures** (e.g. which state issued the sample licence, what the architecture diagram contains). A chunk is relevant if it states those facts, so a text-only index cannot score unless the parser already captured the figure text.

```
python -m app.evaluation.run_eval --dataset eval/visual_questions.json --out eval/visual_results
python -m app.evaluation.run_eval --dataset eval/visual_questions.json --out eval/visual_results --no-visuals
python -m app.evaluation.compare_runs eval/visual_results_text.json eval/visual_results_mm.json
```

`compare_runs` is a paired test over the same questions, which is the right way to ask whether visuals helped.

### Conversational follow-ups

`eval/followups.json` holds multi-turn cases (ambiguous follow-ups and topic switches). Compare how the retrieval query is built:

```
python -m app.evaluation.followup_eval
```

It reports `question_only` vs `concat_history` (the earlier behaviour) vs `rewritten`, and saves the rewrites so runs are reproducible.

Output: Hit@K, MRR with 95% bootstrap confidence intervals per strategy (FAISS / BM25 / hybrid), plus a breakdown by question type, saved to `eval/results_*.md`. Run unit tests with `pytest`.

### Key Observations

- **Hybrid retrieval did not generalise as well as the first result suggested.** It clearly beat both single retrievers on the development paper, but on the held-out papers it only tied BM25 (and was slightly worse at depth 5). The honest reading is "no worse than the best single retriever, not reliably better".
- **Dense retrieval alone (FAISS, MiniLM embeddings) was the weakest** on both sets.
- **The reranker has a clear effect in one setting only:** figure-only questions. On text questions it was inside the noise, and it costs about one second per query, so it is **off by default** (sidebar toggle in the app, `--rerank` in the CLI, or `RERANK=1`).
- **Visual descriptions help when a question needs a figure and are roughly neutral to slightly harmful otherwise.**
- **Reranking and question type:** conceptual questions got worse with the reranker on both sets (held-out: 80% to 40% Hit@1, 2 of 5 questions). The sample is far too small to conclude anything; it is noted as a lead, not a finding.

### Limitations of this evaluation

- 23 held-out questions over four papers is small: the confidence intervals are wide, so differences of a few points are not meaningful.
- Questions were drafted by an LLM from the passages themselves and share wording with their evidence, which favours keyword search (BM25). The held-out BM25 numbers are probably optimistic for real user questions.
- One person wrote and reviewed all questions.
- Passage-level scoring credits only chunks containing the exact evidence quote, so a retriever that returns a different chunk stating the same fact is scored as a miss.
- These are retrieval metrics only. They do not measure answer accuracy, faithfulness, or whether the assistant correctly says "not in the paper" for unanswerable questions.

---

## 📂 Project Structure

```
ResearchLens/
├── app/
│   ├── ingestion/
│   │   ├── parser.py            # LlamaCloud PDF parsing
│   │   ├── visual_analyzer.py   # cached, throttled vision calls + fallbacks
│   │   └── chunker.py           # page documents + chunking
│   ├── retrieval/
│   │   ├── embeddings.py        # Sentence Transformers
│   │   ├── faiss_store.py       # dense index
│   │   ├── bm25.py              # keyword index
│   │   ├── hybrid.py            # EnsembleRetriever (configurable weights)
│   │   └── reranker.py          # cross-encoder reranking
│   ├── generation/
│   │   ├── query_rewriter.py    # follow-up -> standalone query
│   │   └── llm.py               # prompt building + Groq call
│   ├── evaluation/
│   │   ├── run_eval.py          # multi-paper retrieval evaluation
│   │   ├── metrics.py           # Hit@K, Recall@K, MRR, bootstrap CI
│   │   ├── passage_match.py     # passage-level relevance
│   │   ├── generate_questions.py# LLM-drafted questions for review
│   │   ├── review_drafts.py     # interactive review + merge of drafts
│   │   ├── compare_runs.py      # paired comparison of two runs
│   │   ├── followup_eval.py     # follow-up query strategies benchmark
│   │   ├── retrieval_eval.py    # legacy page-level Recall@K
│   │   └── answer_eval.py       # lexical overlap + LLM judge
│   ├── pipeline.py              # ingestion -> retriever (shared)
│   └── main.py                  # optional FastAPI service
│
├── data/
│   └── papers/                  # PDFs used by the evaluation set
├── .streamlit/config.toml
├── .devcontainer/
├── eval/
│   ├── dataset.json             # single-turn evaluation questions
│   ├── followups.json           # multi-turn follow-up cases
│   └── visual_questions.json    # figure-only questions (fact-level relevance)
├── tests/                       # unit tests (pytest)
├── main.py                      # command-line interface
├── streamlit_app.py             # web UI
├── requirements.txt
├── requirements-api.txt
└── .env.example
```

---

## 🚀 Installation and Setup

Follow these steps to run ResearchLens locally.

### Prerequisites

- Python 3.10 or higher
- Git
- API keys for LlamaCloud, Google Gemini, and Groq

### 1. Clone the Repository

```bash
git clone https://github.com/nirwaniadhau/ResearchLens.git

cd ResearchLens
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv

.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy the template and fill in your keys:

```
cp .env.example .env      # Windows: copy .env.example .env
```

The file needs these credentials:

```env
LLAMA_CLOUD_API_KEY=your_llama_cloud_api_key

GEMINI_API_KEY=your_gemini_api_key

GROQ_API_KEY=your_groq_api_key
```

**Important:** Never commit your `.env` file or expose your API credentials publicly.

### Optional: vision provider settings

Visual analysis is configured through environment variables (see `.env.example`): `GEMINI_API_KEY`, `GEMINI_MODELS` (comma-separated, each model has its own free quota), `GEMINI_RPM`, `GROQ_VISION_MODEL` (or `off`), `GROQ_VISION_RPM`, `VISUAL_CACHE_DIR`. With no keys set, ingestion still works as text-only.

### 5. Run the Application

**Web app (Streamlit):**

```
streamlit run streamlit_app.py
```

**Command line** (ingests the PDF once, saves the index, then chats):

```
python main.py data/papers/sample_paper_dlp.pdf
python main.py data/papers/sample_paper_dlp.pdf --rebuild      # force re-ingestion
python main.py data/papers/sample_paper_dlp.pdf --index-only   # build index, no chat
```

**REST API** (needs an index from the CLI step above):

```
pip install -r requirements-api.txt
uvicorn app.main:app --reload
```

---

## 💬 Example Questions

After uploading a research paper, users can ask questions such as:

- What is the main objective of this research?
- What problem does the proposed methodology address?
- What are the key contributions of this paper?
- Explain the architecture of the proposed system.
- What datasets were used in the experiments?
- What performance metrics were reported?
- What are the limitations of the proposed approach?
- Explain the important diagrams and figures in the paper.

---

## 🔮 Future Improvements

- Decide the reranking default on a larger, independently written question set.
- An answer-level check that the assistant declines unanswerable questions.
- More comprehensive RAG evaluation using faithfulness and answer-relevance metrics.
- Clickable citations with supporting PDF page previews.
- Multi-document question answering and research-paper comparison.
- Automated unit and integration testing.
- Improved extraction of complex tables, charts, and diagrams.

---

## ⚠️ Current Limitations

- Document parsing and visual analysis depend on external API availability and quotas. Free vision tiers are small (one tested Gemini model allowed 5 requests/min and 20/day), so large documents may fall back to text-only for some pages; the app reports when this happens. Figure-page detection is a size heuristic and can miss small figures.
- Processing large documents may take longer depending on document complexity and API response times.
- Visual understanding may be limited for complex diagrams or low-quality scanned pages.
- LLM-generated responses should be verified against the original research paper.
- Uploaded documents are processed for the active application session; persistent document storage is not currently provided.

---

## 👨‍💻 Author

**Nirwani Adhau**

Computer Science Engineering Student
Vishwakarma Institute of Technology, Pune

- GitHub: [@nirwaniadhau](https://github.com/nirwaniadhau)
- Project: [ResearchLens](https://github.com/nirwaniadhau/ResearchLens)
- Live Application: [Try ResearchLens](https://researchlens-kitf3mbd3e5ufbspadjvjg.streamlit.app/)

---

\<p align="center">
&#x20; \<strong>ResearchLens — Making research papers easier to understand through AI.\</strong>
\</p>
