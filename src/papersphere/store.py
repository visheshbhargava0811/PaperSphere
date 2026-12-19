"""SQLite metadata store.

Holding 1.7M abstracts in a pandas DataFrame costs several GB of RAM, so paper
metadata lives in SQLite instead. A paper's `rowid` equals its vector id in the
FAISS index, so a search returns ids and we fetch only the top-k rows.

The same database caches BART summaries, so a paper is summarized once.
"""

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    rowid        INTEGER PRIMARY KEY,   -- == FAISS vector id (0-based)
    arxiv_id     TEXT,
    title        TEXT NOT NULL,
    abstract     TEXT NOT NULL,
    authors      TEXT,                  -- JSON list of "First Last"
    categories   TEXT,
    update_date  TEXT
);
CREATE INDEX IF NOT EXISTS idx_papers_arxiv ON papers(arxiv_id);
CREATE TABLE IF NOT EXISTS summaries (
    rowid    INTEGER PRIMARY KEY,
    model    TEXT NOT NULL,
    summary  TEXT NOT NULL
);
"""

COLUMNS = ["rowid", "arxiv_id", "title", "abstract", "authors", "categories", "update_date"]


class PaperStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        # check_same_thread=False: Streamlit serves sessions from worker threads.
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    # ---------- writes (offline) ----------
    def insert_many(self, rows: Iterable[dict]) -> None:
        self.conn.executemany(
            "INSERT INTO papers (rowid, arxiv_id, title, abstract, authors, categories, update_date) "
            "VALUES (:rowid, :arxiv_id, :title, :abstract, :authors, :categories, :update_date)",
            rows,
        )

    def commit(self) -> None:
        self.conn.commit()

    def reset(self) -> None:
        self.conn.executescript("DELETE FROM papers; DELETE FROM summaries;")
        self.conn.commit()

    # ---------- reads ----------
    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    def get(self, ids: list[int]) -> list[dict]:
        """Fetch papers by id, preserving the order of `ids`."""
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        cur = self.conn.execute(
            f"SELECT {', '.join(COLUMNS)} FROM papers WHERE rowid IN ({marks})", ids
        )
        by_id = {r[0]: _row_to_dict(r) for r in cur.fetchall()}
        return [by_id[i] for i in ids if i in by_id]

    def get_by_arxiv_id(self, arxiv_id: str) -> dict | None:
        r = self.conn.execute(
            f"SELECT {', '.join(COLUMNS)} FROM papers WHERE arxiv_id = ?", (arxiv_id,)
        ).fetchone()
        return _row_to_dict(r) if r else None

    def iter_texts(self, start: int = 0, batch: int = 10_000) -> Iterator[tuple[int, list[str]]]:
        """Yield (first_rowid, ["title. abstract", ...]) in rowid order from `start`."""
        last = start - 1
        while True:
            cur = self.conn.execute(
                "SELECT rowid, title, abstract FROM papers WHERE rowid > ? ORDER BY rowid LIMIT ?",
                (last, batch),
            )
            rows = cur.fetchall()
            if not rows:
                return
            yield rows[0][0], [paper_text(t, a) for _, t, a in rows]
            last = rows[-1][0]

    # ---------- summary cache ----------
    def cached_summaries(self, ids: list[int], model: str) -> dict[int, str]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        cur = self.conn.execute(
            f"SELECT rowid, summary FROM summaries WHERE model = ? AND rowid IN ({marks})",
            [model, *ids],
        )
        return dict(cur.fetchall())

    def save_summaries(self, items: dict[int, str], model: str) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO summaries (rowid, model, summary) VALUES (?, ?, ?)",
            [(i, model, s) for i, s in items.items()],
        )
        self.conn.commit()


def paper_text(title: str, abstract: str) -> str:
    """Text that gets embedded for a paper: title + abstract."""
    return f"{title.strip()}. {abstract.strip()}"


def _row_to_dict(r) -> dict:
    d = dict(zip(COLUMNS, r))
    d["authors"] = json.loads(d["authors"]) if d["authors"] else []
    return d
