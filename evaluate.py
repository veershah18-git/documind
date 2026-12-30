"""
evaluate.py - runs the 20-question test set through the SAME answer_question()
function the UI uses, then reports accuracy.

Usage:
    python evaluate.py              # default: 3 s pause between API calls
    python evaluate.py --delay 6    # if you hit free-tier rate limits (429)
"""
import argparse
import json
import re
import time

from src import config
from src.generation import answer_question

QUESTIONS_FILE = config.BASE_DIR / "tests" / "eval_questions.json"
RESULTS_FILE = config.BASE_DIR / "tests" / "eval_results.json"


def keywords_match(answer: str, keywords: list[str]) -> bool:
    """Every keyword must appear; 'a|b' means either a or b is fine."""
    text = re.sub(r"\[[\d,\s]+\]", " ", answer.lower())  # citations are not answers

    def hit(word: str) -> bool:
        end = r"(?!\.?\d)" if word[-1].isdigit() else ""  # "5" must not match "5.5" or "50"
        return re.search(r"(?<!\w)(?<!\d\.)" + re.escape(word) + end, text) is not None

    return all(any(hit(alt.strip()) for alt in kw.lower().split("|")) for kw in keywords)


def ask(question: str, history: list[dict] | None = None, retries: int = 2, wait: int = 20) -> dict:
    """Free-tier APIs rate-limit; retry a couple of times before giving up."""
    for attempt in range(retries + 1):
        result = answer_question(question, history)
        if result["reason"] != "llm_error":
            return result
        if attempt < retries:
            print(f"      (API error, retrying in {wait}s...)")
            time.sleep(wait)
    return result


def pct(part: int, whole: int) -> str:
    return f"{part}/{whole} = {100 * part / whole:.0f}%" if whole else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=3.0,
                        help="seconds to wait after each LLM call")
    parser.add_argument("--questions", default=QUESTIONS_FILE.name,
                        help="question file inside tests/")
    args = parser.parse_args()

    cases = json.loads((QUESTIONS_FILE.parent / args.questions).read_text(encoding="utf-8"))
    rows = []

    for i, case in enumerate(cases, start=1):
        r = ask(case["question"], case.get("history"))
        answerable = case["page"] is not None
        retrieved_pages = [c["page"] for c in r["chunks"]]
        cited_pages = [s["page"] for s in r["sources"]]
        best = min((c["distance"] for c in r["chunks"]), default=None)

        if answerable:
            retrieval_ok = case["page"] in retrieved_pages
            answer_ok = r["found"] and keywords_match(r["answer"], case["keywords"])
            citation_ok = case["page"] in cited_pages
            passed = answer_ok
        else:
            retrieval_ok = answer_ok = citation_ok = None
            passed = not r["found"]  # correct behaviour = refuse

        rows.append({"id": i, "question": case["question"], "answerable": answerable,
                     "expected_page": case["page"], "passed": passed,
                     "retrieval_ok": retrieval_ok, "citation_ok": citation_ok,
                     "found": r["found"], "reason": r["reason"],
                     "best_distance": best, "answer": r["answer"]})

        mark = "PASS" if passed else "FAIL"
        kind = "answerable  " if answerable else "unanswerable"
        print(f"[{mark}] Q{i:02d} {kind} | {case['question']}")
        if not passed:
            print(f"        -> found={r['found']} reason={r['reason']} | {r['answer'][:150]}")

        # Only pause after real API calls (distance-gated questions cost nothing).
        if r["reason"] in ("ok", "llm_not_found", "llm_error"):
            time.sleep(args.delay)

    # ---------------- summary ----------------
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    errors = sum(1 for r in rows if r["reason"] == "llm_error")

    print("\n" + "=" * 52)
    print("DOCUMIND EVALUATION")
    print("=" * 52)
    print(f"Overall accuracy      : {pct(sum(r['passed'] for r in rows), len(rows))}")
    print(f"Answer accuracy       : {pct(sum(r['passed'] for r in ans), len(ans))}   (answerable)")
    print(f"Retrieval hit rate    : {pct(sum(r['retrieval_ok'] for r in ans), len(ans))}   (right page in top {config.TOP_K})")
    print(f"Citation accuracy     : {pct(sum(r['citation_ok'] for r in ans), len(ans))}   (shown source = right page)")
    print(f"Refusal accuracy      : {pct(sum(r['passed'] for r in unans), len(unans))}   (unanswerable)")
    if errors:
        print(f"WARNING: {errors} question(s) hit API errors; rerun with --delay 6 for a clean score.")

    # ------- threshold sweep: uses only stored distances, no API calls -------
    print("\nDistance-gate sweep (is 0.80 a sensible threshold?)")
    print("threshold | answerable wrongly blocked | unanswerable blocked early")
    for t in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        bad = sum(1 for r in ans if r["best_distance"] is not None and r["best_distance"] > t)
        good = sum(1 for r in unans if r["best_distance"] is not None and r["best_distance"] > t)
        marker = "  <- current" if abs(t - config.RELEVANCE_THRESHOLD) < 1e-9 else ""
        print(f"   {t:.2f}   |        {bad:>2}/{len(ans)}              |        {good}/{len(unans)}{marker}")

    RESULTS_FILE.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nDetailed results saved to {RESULTS_FILE.relative_to(config.BASE_DIR)}")


if __name__ == "__main__":
    main()