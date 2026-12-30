"""
Retrieval: question -> embed -> nearest chunks from ChromaDB.
Returns plain dicts so the generation layer and the UI don't need to know
anything about Chroma.
"""
from collections import Counter

from src import config, keyword_index
from src.ingestion import get_collection, get_embedder, sync_keyword_index


def retrieve(question: str, top_k: int = config.TOP_K,
             sources: list[str] | None = None,
             previous_question: str | None = None) -> list[dict]:
    """Hybrid search: vector ranking + BM25 ranking, merged by Reciprocal Rank Fusion.

    Each item: {"text", "source", "page", "distance"}, best first.
    With previous_question, a second query (previous + current) is also run,
    so follow-ups such as "and the second one?" can find their topic.
    """
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []
    sync_keyword_index()

    queries = [question]
    if previous_question:
        queries.append(f"{previous_question} {question}")

    embeddings = get_embedder().encode(queries, normalize_embeddings=True).tolist()
    res = collection.query(
        query_embeddings=embeddings,
        n_results=min(config.CANDIDATES, total),
        where={"source": {"$in": sources}} if sources else None,
        include=["documents", "metadatas", "distances"],
    )

    found, fused = {}, Counter()
    for q, query in enumerate(queries):
        for i, text, meta, dist in zip(res["ids"][q], res["documents"][q],
                                       res["metadatas"][q], res["distances"][q]):
            if i not in found or dist < found[i]["distance"]:
                found[i] = {"text": text, "source": meta["source"], "page": meta["page"],
                            "distance": round(float(dist), 3)}
        by_keyword = keyword_index.search(query, config.CANDIDATES, sources)
        for ranking, weight in ((res["ids"][q], 1.0), (by_keyword, config.KEYWORD_WEIGHT)):
            for rank, i in enumerate(ranking):
                fused[i] += weight / (config.RRF_K + rank)

    best = [i for i, _ in fused.most_common(top_k)]

    # Chunks found only by keywords have no vector distance yet: compute it.
    missing = [i for i in best if i not in found]
    if missing:
        extra = collection.get(ids=missing, include=["documents", "metadatas", "embeddings"])
        for i, text, meta, emb in zip(extra["ids"], extra["documents"],
                                      extra["metadatas"], extra["embeddings"]):
            dist = 1 - max(sum(a * b for a, b in zip(e, emb)) for e in embeddings)
            found[i] = {"text": text, "source": meta["source"], "page": meta["page"],
                        "distance": round(float(dist), 3)}

    return [found[i] for i in best]
