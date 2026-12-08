import os

import pymupdf

from app.ingestion.parser import parse_pdf
from app.ingestion.visual_analyzer import (
    IngestionReport,
    create_visual_analyzer,
    page_has_figures
)
from app.ingestion.chunker import (
    create_documents,
    chunk_documents
)

from app.retrieval.embeddings import (
    create_embedding_model
)
from app.retrieval.faiss_store import (
    create_faiss_store
)
from app.retrieval.bm25 import (
    create_bm25_retriever
)
from app.retrieval.hybrid import (
    create_hybrid_retriever
)
from app.retrieval.reranker import (
    LazyCrossEncoder,
    RerankingRetriever,
    SwitchableRetriever
)


def build_index(pdf_path, embeddings=None, use_visuals=True,
                return_report=False, analyzer=None):
    """
    Ingest a PDF and return the FAISS vector store.
    This is the single implementation of the ingestion
    flow, shared by the Streamlit app and the CLI.

    PDF
      ↓
    LlamaCloud
      ↓
    PyMuPDF + Gemini
      ↓
    Documents
      ↓
    Chunks
      ↓
    FAISS vector store
    """

    print("\n========================================")
    print("STARTING DOCUMENT PROCESSING")
    print("========================================")

    # ========================================================
    # 1. CREATE EMBEDDING MODEL
    # ========================================================

    if embeddings is None:
        embeddings = create_embedding_model()

    print("✓ Embedding model loaded")

    # ========================================================
    # 2. PARSE PDF USING LLAMACLOUD
    # ========================================================

    print("\nParsing PDF with LlamaCloud...")

    parsed_pages = parse_pdf(
        pdf_path
    )

    print(
        f"✓ PDF parsed: {len(parsed_pages)} pages"
    )

    # ========================================================
    # 3. VISUAL ANALYZER (cached, throttled, with fallbacks)
    # ========================================================

    report = IngestionReport()

    if use_visuals and analyzer is None:
        analyzer = create_visual_analyzer()

    if use_visuals and not analyzer.providers:
        print("⚠ No vision provider configured (set GEMINI_API_KEY "
              "and/or GROQ_API_KEY). Visual analysis will be skipped.")

    # ========================================================
    # 4. PROCESS VISUAL INFORMATION
    # ========================================================

    print("\n========================================")
    print("ANALYZING PDF VISUALS")
    print("========================================")

    pdf_document = pymupdf.open(
        pdf_path
    )

    report.total_pages = len(pdf_document)

    page_contents = []

    for page_index in range(len(pdf_document)):

        page = pdf_document[page_index]
        page_number = page_index + 1

        parsed_page = parsed_pages[page_index]

        visual_description = ""

        if use_visuals and page_has_figures(page):

            print(f"Page {page_number}: analysing figures "
                  f"({len(analyzer.available)} provider(s) available)...",
                  flush=True)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
            result = analyzer.describe_page(pix.tobytes("png"))

            if result.status == "failed":
                report.failed_pages.append(page_number)
                print(f"Page {page_number}: ⚠ visual analysis FAILED "
                      "(text only)")
            else:
                visual_description = result.text
                if result.status == "ok":
                    report.described += 1
                elif result.status == "cached":
                    report.cached += 1
                else:
                    report.no_visual += 1
                key = result.provider or "none"
                report.by_provider[key] = (
                    report.by_provider.get(key, 0) + 1
                )
                print(f"Page {page_number}: {result.status} "
                      f"({result.provider or 'n/a'})")
        else:
            report.skipped_no_figures += 1

        page_contents.append(
            {
                "page_number": page_number,
                "text": parsed_page.markdown,
                "visual_description": visual_description
            }
        )

    pdf_document.close()

    if use_visuals:
        print("\n" + report.summary())

    # ========================================================
    # 5. CREATE DOCUMENTS
    # ========================================================

    documents = create_documents(
        page_contents,
        pdf_path
    )

    print(
        f"✓ Documents created: "
        f"{len(documents)}"
    )

    # ========================================================
    # 6. CHUNK DOCUMENTS
    # ========================================================

    chunks = chunk_documents(
        documents
    )

    print(
        f"✓ Chunks created: "
        f"{len(chunks)}"
    )

    # ========================================================
    # 7. CREATE FAISS
    # ========================================================

    vector_store = create_faiss_store(
        chunks,
        embeddings
    )

    print(
        "✓ FAISS vector store created"
    )

    print("\n========================================")
    print("DOCUMENT PROCESSING COMPLETE")
    print("========================================")

    if return_report:
        return vector_store, report

    return vector_store


def build_hybrid_retriever(vector_store, k=3, rerank=None, pool_k=10):
    """
    Build the BM25 + FAISS hybrid retriever from an existing vector
    store (freshly built or loaded).

    The result can switch cross-encoder reranking on and off at query time
    (`retriever.use_rerank`). Reranking draws on a wider pool (pool_k per
    retriever, as in the evaluation) and returns the best k. It defaults
    to the RERANK environment variable and is off unless that is "1".
    """

    if rerank is None:
        rerank = os.getenv("RERANK", "0") == "1"

    bm25_retriever = create_bm25_retriever(
        vector_store,
        k=k
    )

    plain = create_hybrid_retriever(
        vector_store,
        bm25_retriever,
        k=k
    )

    pool = create_hybrid_retriever(
        vector_store,
        create_bm25_retriever(vector_store, k=pool_k),
        k=pool_k
    )

    return SwitchableRetriever(
        plain,
        RerankingRetriever(pool, LazyCrossEncoder(), top_n=k),
        use_rerank=rerank
    )


def build_retrieval_pipeline(pdf_path, return_report=False):
    """
    Process an uploaded PDF and return the complete hybrid retriever.
    With return_report=True returns (retriever, IngestionReport) so the
    caller can warn about pages whose visual analysis failed.
    """

    vector_store, report = build_index(pdf_path, return_report=True)

    retriever = build_hybrid_retriever(vector_store)

    if return_report:
        return retriever, report

    return retriever
