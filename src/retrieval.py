"""
Retrieval: question -> embed -> nearest chunks from ChromaDB.
Returns plain dicts so the generation layer and the UI don't need to know
anything about Chroma.
"""
from src import config
from src.ingestion import get_collection, get_embedder


def retrieve(question: str, top_k: int = config.TOP_K,
             sources: list[str] | None = None) -> list[dict]:
    """Return the top_k most similar chunks, best first.

    Each item: {"text", "source", "page", "distance"}.
    `sources` optionally restricts the search to specific PDFs
    (a sidebar filter in the UI).
    """
    collection = get_collection()
    total = collection.count()
    if total == 0:  # nothing uploaded yet
        return []

    # IMPORTANT: embed the question with the SAME model and settings used
    # for the chunks. Vectors from different models are not comparable.
    q_emb = get_embedder().encode([question], normalize_embeddings=True).tolist()

    # Metadata filter: only search inside the chosen files.
    where = {"source": {"$in": sources}} if sources else None

    res = collection.query(
        query_embeddings=q_emb,
        n_results=min(top_k, total),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        chunks.append({
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "distance": round(float(dist), 3),  # cosine distance: lower = more similar
        })
    return chunks