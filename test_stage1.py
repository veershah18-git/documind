from src.ingestion import ingest_pdf, get_collection, get_embedder, list_sources
from src import config

pdf = config.SAMPLE_DIR / "AIML401_Course_Handbook.pdf"
print("Ingesting:", ingest_pdf(str(pdf), pdf.name))

col = get_collection()
print("Total chunks in DB:", col.count())
print("Sources:", list_sources())

# Look at two stored chunks and their metadata
sample = col.get(limit=2, include=["documents", "metadatas"])
for doc, meta in zip(sample["documents"], sample["metadatas"]):
    print("\n---", meta)
    print(doc)

# Quick sanity search (the proper version is Stage 2)
q = get_embedder().encode(["What is the minimum attendance required?"],
                          normalize_embeddings=True).tolist()
res = col.query(query_embeddings=q, n_results=2, include=["documents", "metadatas", "distances"])
print("\n=== Quick search ===")
for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
    print(f"[page {meta['page']}] distance={dist:.3f} -> {doc[:120]}...")