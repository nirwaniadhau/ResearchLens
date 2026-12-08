from langchain_classic.retrievers import EnsembleRetriever


def create_hybrid_retriever(
    vector_store,
    bm25_retriever,
    k=3,
    weights=(0.5, 0.5)
):
    """
    Create a hybrid retriever combining
    FAISS semantic search and BM25 keyword search.
    weights = (faiss_weight, bm25_weight), default equal.
    """

    faiss_retriever = vector_store.as_retriever(
        search_kwargs={
            "k": k
        }
    )

    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            faiss_retriever,
            bm25_retriever
        ],
        weights=list(weights)  # [faiss, bm25]
    )

    print("✓ Hybrid retriever created.")

    return hybrid_retriever