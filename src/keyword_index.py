"""On-disk BM25 keyword index (SQLite FTS5, built into Python). Stays fast with many PDFs."""
import re
import sqlite3
from contextlib import contextmanager

from src import config

STOP = set("a an and are as at be by did do does for from how in is it its of on or "
           "that the this to was were what when where which who whom why with".split())


@contextmanager
def _db():
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.CHROMA_DIR / "keywords.sqlite3", timeout=30)
    try:
        with con:  # commits on success
            con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS kw USING fts5("
                        "id UNINDEXED, source UNINDEXED, body, tokenize='porter unicode61')")
            yield con
    finally:
        con.close()


def add(ids: list[str], sources: list[str], texts: list[str]) -> None:
    with _db() as con:
        con.executemany("INSERT INTO kw VALUES (?,?,?)", zip(ids, sources, texts))


def delete(source: str) -> None:
    with _db() as con:
        con.execute("DELETE FROM kw WHERE source = ?", (source,))


def count() -> int:
    with _db() as con:
        return con.execute("SELECT count(*) FROM kw").fetchone()[0]


def list_sources() -> list[str]:
    with _db() as con:
        return [r[0] for r in con.execute("SELECT DISTINCT source FROM kw ORDER BY source")]


def search(query: str, limit: int, sources: list[str] | None = None) -> list[str]:
    """Chunk ids, best keyword match first."""
    words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOP]
    if not words:
        return []
    sql, args = "SELECT id FROM kw WHERE kw MATCH ?", [" OR ".join(f'"{w}"' for w in words)]
    if sources:
        sql += f" AND source IN ({','.join('?' * len(sources))})"
        args += sources
    with _db() as con:
        return [r[0] for r in con.execute(sql + " ORDER BY bm25(kw) LIMIT ?", args + [limit])]
