"""
Ingestion pipeline: PDF -> text per page -> chunks -> embeddings -> ChromaDB.
"""
import re
from functools import lru_cache

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src import config, keyword_index


# lru_cache = load once, reuse everywhere. Loading the model takes seconds,
# and Streamlit re-runs the script on every click, so we must not reload it.
@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_collection():
    # PersistentClient saves to disk, so the index survives app restarts.
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    # Cosine distance: 0 = identical meaning, larger = less similar.
    # This makes the "not found" threshold in Stage 3 easy to reason about.
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def extract_pages(pdf_file) -> list[tuple[int, str]]:
    """Return [(page_number, cleaned_text), ...]. Accepts a path or a file-like
    object (Streamlit uploads are file-like). Page numbers start at 1."""
    reader = PdfReader(pdf_file)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()  # collapse newlines/extra spaces
        if text:  # scanned (image-only) pages give no text and are skipped
            pages.append((page_num, text))
    return pages


def chunk_text(text: str, size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Sliding-window chunker that prefers to cut at a space, not mid-word."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # look for the last space in the second half of the window
            cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # step back by `overlap`, always move forward
        # Snap forward to the next space so a chunk never starts mid-word.
        # Design choice: readable citations are worth losing a few characters of overlap.
        nxt = text.find(" ", start, end)
        if nxt != -1:
            start = nxt + 1
    return chunks


def ingest_pdf(pdf_file, filename: str) -> dict:
    """Full pipeline for one PDF. Returns simple stats for the UI."""
    collection = get_collection()
    embedder = get_embedder()

    # Remove old chunks of the same file, so re-uploading never creates duplicates.
    delete_source(filename)

    ids, docs, metas = [], [], []
    pages = extract_pages(pdf_file)
    for page_num, text in pages:
        # We chunk PER PAGE, so every chunk has exactly one correct page number.
        # Trade-off: a sentence spanning two pages is split. Citations matter more here.
        for idx, chunk in enumerate(chunk_text(text)):
            ids.append(f"{filename}::p{page_num}::c{idx}")
            docs.append(chunk)
            metas.append({"source": filename, "page": page_num, "chunk": idx})

    if not docs:
        return {"filename": filename, "pages": 0, "chunks": 0}

    # Write in batches: Chroma rejects very large single writes.
    # normalize_embeddings=True keeps vectors at unit length, as cosine expects.
    for i in range(0, len(docs), 500):
        part = slice(i, i + 500)
        embeddings = embedder.encode(docs[part], normalize_embeddings=True).tolist()
        collection.upsert(ids=ids[part], documents=docs[part],
                          embeddings=embeddings, metadatas=metas[part])
        keyword_index.add(ids[part], [filename] * len(docs[part]), docs[part])
    return {"filename": filename, "pages": len(pages), "chunks": len(docs)}


def sync_keyword_index() -> None:
    """Rebuild the keyword index if it is out of step (e.g. PDFs indexed by an older version)."""
    collection = get_collection()
    if keyword_index.count() == collection.count():
        return
    data = collection.get(include=["documents", "metadatas"])
    for source in keyword_index.list_sources():
        keyword_index.delete(source)
    keyword_index.add(data["ids"], [m["source"] for m in data["metadatas"]], data["documents"])


def list_sources() -> list[str]:
    """Names of all PDFs currently indexed (for the sidebar in Stage 4)."""
    sync_keyword_index()
    return keyword_index.list_sources()


def delete_source(filename: str) -> None:
    get_collection().delete(where={"source": filename})
    keyword_index.delete(filename)


if __name__ == "__main__":
    # Usage: python -m src.ingestion path/to/file.pdf
    import sys
    from pathlib import Path
    path = Path(sys.argv[1])
    print(ingest_pdf(str(path), path.name))