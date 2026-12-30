"""Index every PDF in a folder (including subfolders):  python ingest_folder.py path/to/pdfs"""
import sys
from pathlib import Path

from src.ingestion import ingest_pdf


def main(folder: str) -> None:
    root = Path(folder)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".pdf")
    if not files:
        sys.exit(f"No PDFs found in {root}")
    problems = []
    for n, path in enumerate(files, start=1):
        name = path.relative_to(root).as_posix()  # same file name in two folders stays separate
        try:
            chunks = ingest_pdf(str(path), name)["chunks"]
            if not chunks:
                problems.append(f"{name}: no text (scanned? needs OCR)")
            print(f"[{n}/{len(files)}] {name}: {chunks} chunks")
        except Exception as e:  # one bad file must not stop the rest
            problems.append(f"{name}: {e}")
            print(f"[{n}/{len(files)}] {name}: FAILED")
    print(f"\nIndexed {len(files) - len(problems)} of {len(files)} PDFs.")
    for p in problems:
        print("  problem:", p)


if __name__ == "__main__":
    main(sys.argv[1])
