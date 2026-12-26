"""Local SQLite FTS5 (BM25) RAG index over GEHA FEHB medical plan PDFs."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

import pymupdf

FEHB_DOCS_DIRS = [
    Path(p.strip())
    for p in os.getenv(
        "FEHB_DOCS_DIRS",
        "/Users/dc/geha/crawl_dir/raw/medical/fehb:/Users/dc/geha/crawl_dir/raw/dental/fedvip",
    ).split(":")
    if p.strip()
]
FEHB_DB_PATH = Path(
    os.getenv(
        "FEHB_DB_PATH",
        str(Path(__file__).resolve().parents[1] / "fehb_rag.sqlite3"),
    )
)


def _infer_metadata(filename: str) -> tuple[str, str, str]:
    lower = filename.lower()
    year_match = re.search(r"(20\d{2})", lower)
    year = year_match.group(1) if year_match else ""

    if "elevate-plus" in lower and "elevate-options" in lower:
        plan = "elevate-plus,elevate"
    elif "elevate-plus" in lower:
        plan = "elevate-plus"
    elif "elevate" in lower:
        plan = "elevate"
    elif "hdhp" in lower:
        plan = "hdhp"
    elif "high-and-standard" in lower:
        plan = "high,standard"
    elif "high-option" in lower:
        plan = "high"
    elif "standard-option" in lower:
        plan = "standard"
    elif "medicare" in lower:
        plan = "medicare"
    elif "cdplus" in lower:
        plan = "dental,cdplus"
    elif "dental" in lower or "dentist" in lower:
        plan = "dental,fedvip"
    else:
        plan = "general"

    if "summary-of-benefits" in lower:
        doc_type = "sbc"
    elif "brochure" in lower:
        doc_type = "brochure"
    elif "form" in lower:
        doc_type = "form"
    else:
        doc_type = "guide"

    return year, plan, doc_type


def build_index(
    docs_dirs: list[Path] | None = None, db_path: Path = FEHB_DB_PATH
) -> dict[str, int]:
    """Extract every PDF page into a SQLite FTS5 BM25 index."""
    dirs = docs_dirs if docs_dirs is not None else FEHB_DOCS_DIRS
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".sqlite3.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.executescript(
        """
        CREATE TABLE pages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            year TEXT NOT NULL,
            plan TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            page INTEGER NOT NULL,
            text TEXT NOT NULL
        );
        CREATE INDEX idx_pages_file_page ON pages(filename, page);
        CREATE INDEX idx_pages_year ON pages(year);
        CREATE VIRTUAL TABLE pages_fts USING fts5(
            filename, year, plan, doc_type, text,
            content='pages', content_rowid='id',
            tokenize='porter unicode61'
        );
        """
    )

    pdfs = sorted(p for d in dirs if d.exists() for p in d.glob("*.pdf"))
    total_pages = 0
    rows: list[tuple[str, str, str, str, int, str]] = []
    for pdf_path in pdfs:
        year, plan, doc_type = _infer_metadata(pdf_path.name)
        with pymupdf.open(str(pdf_path)) as doc:
            for page_idx, page in enumerate(doc, start=1):
                text = " ".join(page.get_text("text").split())
                if not text:
                    continue
                rows.append((pdf_path.name, year, plan, doc_type, page_idx, text))
                total_pages += 1

    conn.executemany(
        "INSERT INTO pages (filename, year, plan, doc_type, page, text) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.execute("INSERT INTO pages_fts(pages_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()
    os.replace(tmp_path, db_path)
    return {"pdfs": len(pdfs), "pages": total_pages}


def _ensure_index() -> sqlite3.Connection:
    if not FEHB_DB_PATH.exists():
        build_index()
    conn = sqlite3.connect(str(FEHB_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "get",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "share",
    "that",
    "the",
    "their",
    "this",
    "to",
    "what",
    "when",
    "where",
    "whether",
    "which",
    "who",
    "with",
    "you",
    "your",
}


def _fts_queries(raw: str) -> list[str]:
    tokens = [t for t in re.findall(r"[A-Za-z0-9]+", raw) if t.lower() not in _STOP_WORDS]
    if not tokens:
        tokens = re.findall(r"[A-Za-z0-9]+", raw)
    if not tokens:
        return []
    tokens = tokens[:12]
    queries = []
    if len(tokens) > 1:
        queries.append(" AND ".join(f'"{t}"' for t in tokens))
    queries.append(" OR ".join(f'"{t}"' for t in tokens))
    return queries


def search_pages(
    query: str,
    year: str = "",
    plan: str = "",
    top_k: int = 5,
) -> list[dict[str, str | int]]:
    fts_queries = _fts_queries(query)
    if not fts_queries:
        return []

    limit = max(1, min(top_k, 10))
    conn = _ensure_index()
    try:
        seen: set[tuple[str, int]] = set()
        results: list[dict[str, str | int]] = []
        for fts_q in fts_queries:
            if len(results) >= limit:
                break
            where = ["pages_fts MATCH ?"]
            params: list[str | int] = [fts_q]
            if year.strip():
                where.append("p.year = ?")
                params.append(year.strip())
            if plan.strip():
                where.append("p.plan LIKE ?")
                params.append(f"%{plan.strip().lower()}%")

            sql = f"""
                SELECT p.filename, p.year, p.plan, p.doc_type, p.page,
                       snippet(pages_fts, 4, '[', ']', ' ... ', 40) AS snippet
                FROM pages_fts
                JOIN pages p ON p.id = pages_fts.rowid
                WHERE {" AND ".join(where)}
                ORDER BY bm25(pages_fts)
                LIMIT ?
            """
            params.append(limit)
            for r in conn.execute(sql, params).fetchall():
                key = (r["filename"], r["page"])
                if key not in seen:
                    seen.add(key)
                    results.append(dict(r))
                    if len(results) >= limit:
                        break
        return results
    finally:
        conn.close()


def read_page(filename: str, page: int, max_chars: int = 4000) -> str:
    conn = _ensure_index()
    try:
        row = conn.execute(
            "SELECT filename, page, text FROM pages WHERE filename = ? AND page = ?",
            (filename, page),
        ).fetchone()
        if row is None:
            return f"Page {page} not found in {filename}."
        text = str(row["text"])
        if len(text) > max_chars:
            text = text[:max_chars] + "... [truncated]"
        return f"[{row['filename']}, p. {row['page']}]\n{text}"
    finally:
        conn.close()


if __name__ == "__main__":
    stats = build_index()
    print(f"Indexed {stats['pdfs']} PDFs ({stats['pages']} pages) into {FEHB_DB_PATH}")
