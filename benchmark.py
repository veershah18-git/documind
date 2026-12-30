"""
Retrieval benchmark on unseen public data (SQuAD 2.0 dev set). No Gemini calls.

  1. Download dev-v2.0.json from github.com/rajpurkar/SQuAD-explorer (dataset folder)
  2. python benchmark.py dev-v2.0.json

Builds a few hundred PDFs in a temporary folder (your own index is untouched),
then checks whether the passage holding the answer is retrieved.
Odd/even articles are split so settings are chosen on one half and reported on the other.
Needs: pip install reportlab
"""
import json
import random
import sys
import tempfile
import textwrap
from pathlib import Path

from reportlab.pdfgen import canvas

from src import config


def make_corpus(data: list, out: Path, per_pdf: int = 5) -> list[dict]:
    questions, n = [], 0
    for a, article in enumerate(data):
        paras = article["paragraphs"]
        for start in range(0, len(paras), per_pdf):
            n += 1
            name = f"doc_{n:04d}.pdf"  # neutral names: no hints from the file name
            pdf = canvas.Canvas(str(out / name))
            for para in paras[start:start + per_pdf]:
                y = 800
                for line in textwrap.wrap(para["context"], 90):
                    if y < 50:
                        pdf.showPage()
                        y = 800
                    pdf.drawString(50, y, line)
                    y -= 14
                pdf.showPage()  # one paragraph per page (long ones may use two)
                for q in para["qas"]:
                    questions.append({"q": q["question"], "source": name, "half": a % 2,
                                      "answers": [x["text"].lower() for x in q["answers"]]})
            pdf.save()
    return questions


def score(chunks: list[dict], case: dict) -> int | None:
    """Rank of the first chunk from the right PDF that contains an answer."""
    for rank, c in enumerate(chunks):
        text = " ".join(c["text"].lower().split())
        if c["source"] == case["source"] and any(a in text for a in case["answers"]):
            return rank
    return None


def main(path: str, sample: int = 600) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        (root / "pdfs").mkdir()
        config.CHROMA_DIR = root / "index"  # never touch the real index
        from ingest_folder import main as ingest_all
        from src.ingestion import get_collection, get_embedder
        from src.retrieval import retrieve

        questions = make_corpus(data, root / "pdfs")
        ingest_all(str(root / "pdfs"))
        rng = random.Random(0)

        def pick(half, answerable):
            pool = [q for q in questions if q["half"] == half and bool(q["answers"]) == answerable]
            return rng.sample(pool, min(sample, len(pool)))

        def vector_only(question):
            emb = get_embedder().encode([question], normalize_embeddings=True).tolist()
            r = get_collection().query(query_embeddings=emb, n_results=10,
                                       include=["documents", "metadatas"])
            return [{"text": t, "source": m["source"]}
                    for t, m in zip(r["documents"][0], r["metadatas"][0])]

        def report(label, search, cases):
            ranks = [score(search(c["q"]), c) for c in cases]
            hits = [sum(r is not None and r < k for r in ranks) / len(cases) for k in (1, 4, 6, 10)]
            mrr = sum(1 / (r + 1) for r in ranks if r is not None) / len(cases)
            print(f"{label:<24}" + "".join(f"{h:8.1%}" for h in hits) + f"{mrr:8.3f}")

        header = f"{'':<24}{'top1':>8}{'top4':>8}{'top6':>8}{'top10':>8}{'MRR':>8}"
        tune, test = pick(0, True), pick(1, True)

        print("\nTUNING half (choose KEYWORD_WEIGHT here)\n" + header)
        report("vector only (original)", vector_only, tune)
        chosen = config.KEYWORD_WEIGHT
        for w in (1.0, 2.0, 3.0, 5.0):
            config.KEYWORD_WEIGHT = w
            report(f"hybrid, weight {w}", lambda q: retrieve(q, top_k=10), tune)
        config.KEYWORD_WEIGHT = chosen

        print("\nTEST half (unseen)\n" + header)
        report("vector only (original)", vector_only, test)
        report(f"hybrid, weight {chosen}", lambda q: retrieve(q, top_k=10), test)

        print("\nDistance gate on TEST half (share skipped before reaching the LLM)")
        for label, cases in (("answerable (bad)", test), ("unanswerable", pick(1, False))):
            best = [min(c["distance"] for c in retrieve(q["q"])) for q in cases]
            print(f"{label:<20}" + "  ".join(
                f">{t}: {sum(d > t for d in best) / len(best):.1%}" for t in (0.6, 0.7, 0.8)))


if __name__ == "__main__":
    main(sys.argv[1])
