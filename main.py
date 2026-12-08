"""
ResearchLens command-line interface.

Usage:
    python main.py data/papers/sample_paper_dlp.pdf            # ingest (if needed) and chat
    python main.py data/papers/sample_paper_dlp.pdf --rebuild  # force re-ingestion
    python main.py --index-only data/papers/sample_paper_dlp.pdf  # build index, no chat

The FAISS index is saved to FAISS_PATH so the FastAPI service
(app/main.py) can load it without re-ingesting.
"""

import argparse
import os

from dotenv import load_dotenv

from app.pipeline import build_index, build_hybrid_retriever
from app.retrieval.embeddings import create_embedding_model
from app.retrieval.faiss_store import load_faiss_store, save_faiss_store
from app.generation.llm import create_groq_client, answer_question

load_dotenv()

FAISS_PATH = os.getenv("FAISS_PATH", "vectorstore/researchlens_faiss")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chat with a research paper using ResearchLens."
    )
    parser.add_argument("pdf_path", help="Path to the research paper PDF")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore any saved index and ingest the PDF again",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Build and save the index, then exit",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Reorder candidates with a cross-encoder (about 1 s slower "
             "per question; see the README for when it helps)",
    )
    return parser.parse_args()


def get_vector_store(pdf_path, rebuild):
    embeddings = create_embedding_model()

    if os.path.exists(FAISS_PATH) and not rebuild:
        print(f"Loading existing index from {FAISS_PATH} "
              "(use --rebuild to re-ingest)")
        return load_faiss_store(FAISS_PATH, embeddings)

    vector_store = build_index(pdf_path, embeddings=embeddings)
    save_faiss_store(vector_store, FAISS_PATH)
    return vector_store


def chat_loop(retriever, groq_client):
    history = []
    print("\nAsk questions about the paper. Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            break
        if not question:
            continue

        try:
            answer, docs = answer_question(
                question, retriever, groq_client, history
            )
        except Exception as error:
            print(f"\nError while answering: {error}")
            continue

        pages = sorted({d.metadata.get("page") for d in docs
                        if d.metadata.get("page") is not None})
        print(f"\nResearchLens:\n{answer}\n\nRetrieved pages: {pages}")

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


def main():
    args = parse_args()

    if not os.path.isfile(args.pdf_path):
        raise SystemExit(f"PDF not found: {args.pdf_path}")

    vector_store = get_vector_store(args.pdf_path, args.rebuild)

    if args.index_only:
        print("Index ready.")
        return

    retriever = build_hybrid_retriever(
        vector_store, rerank=True if args.rerank else None
    )
    chat_loop(retriever, create_groq_client())


if __name__ == "__main__":
    main()
