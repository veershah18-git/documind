from src.retrieval import retrieve

# (question, page where the answer lives, or None if it is NOT in the PDF)
TESTS = [
    ("What is the minimum attendance required?",            2),
    ("Who teaches the course and when are office hours?",   1),
    ("What does the Adam optimizer do?",                    5),
    ("How is the value of K chosen in K-Means?",            4),
    ("What is the F1-score?",                               6),
    ("What is the penalty for late assignments?",           2),
    # --- answers NOT in the PDF ---
    ("What is the capital of France?",                      None),
    ("Who won the 2018 FIFA World Cup?",                    None),
    ("What is the hostel fee?",                             None),
    ("What is the instructor's email address?",             None),
]

in_doc, out_doc, hits = [], [], 0
for question, expected in TESTS:
    chunks = retrieve(question)
    best = chunks[0]["distance"]
    pages = [c["page"] for c in chunks]
    print(f"\nQ: {question}")
    for c in chunks[:3]:
        print(f"   page {c['page']}  dist={c['distance']}  {c['text'][:70]}...")
    if expected is None:
        out_doc.append(best)
        print(f"   -> NOT IN PDF | best distance = {best}")
    else:
        in_doc.append(best)
        ok = expected in pages
        hits += ok
        print(f"   -> expected page {expected} in top {len(pages)}: {'OK' if ok else 'MISS'} | best = {best}")

print("\n===== SUMMARY =====")
print(f"Retrieval hits: {hits}/{len(in_doc)}")
print(f"In-PDF questions : best distances {sorted(in_doc)}")
print(f"Out-of-PDF       : best distances {sorted(out_doc)}")