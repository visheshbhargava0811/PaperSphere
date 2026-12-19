"""Load the raw arXiv metadata snapshot into PaperSphere's metadata store.

Produces:
    data/papers.db                    SQLite: title, abstract, authors, ... per paper
    data/research_papers_eda.parquet  categories / journal / date (Trends page)

By default this ingests the FULL snapshot (~1.7M papers). The file is ~4 GB of
JSON lines, so it is streamed record by record and written to SQLite in
batches; it is never held in memory at once.

Usage:
    uv run python prepare_data.py --input <path>/arxiv-metadata-oai-snapshot.json
    # quick dev build on a uniform random subset:
    uv run python prepare_data.py --input ... --sample 50000

Next step: `uv run python build_index.py` to embed the papers and build the
FAISS index.
"""

import argparse
import json
import random
import re
import time
from typing import Iterator

import pandas as pd

from papersphere import config
from papersphere.categories import CATEGORY_DEFINITIONS
from papersphere.store import PaperStore

_WS = re.compile(r"\s+")


def iter_records(path: str) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def reservoir_sample(records: Iterator[dict], k: int, seed: int = 42) -> list[dict]:
    """Uniform random sample of k records in one pass, O(k) memory."""
    rng = random.Random(seed)
    reservoir: list[dict] = []
    for i, rec in enumerate(records):
        if i < k:
            reservoir.append(rec)
        else:
            j = rng.randint(0, i)
            if j < k:
                reservoir[j] = rec
    return reservoir


def parse_authors(rec: dict) -> list[str]:
    """Prefer the structured `authors_parsed` ([last, first, suffix]) field."""
    parsed = rec.get("authors_parsed")
    if parsed:
        names = []
        for parts in parsed:
            last, first, suffix = (list(parts) + ["", "", ""])[:3]
            name = " ".join(p.strip() for p in (first, last, suffix) if p and p.strip())
            if name:
                names.append(name)
        if names:
            return names
    raw = _WS.sub(" ", rec.get("authors") or "").strip()
    return [a.strip() for a in re.split(r",\s*|\s+and\s+", raw) if a.strip()]


def clean(rec: dict) -> dict | None:
    title = _WS.sub(" ", rec.get("title") or "").strip()
    abstract = _WS.sub(" ", rec.get("abstract") or "").strip()
    if not title or not abstract:
        return None
    return {
        "arxiv_id": rec.get("id"),
        "title": title,
        "abstract": abstract,
        "authors": parse_authors(rec),
        "categories": (rec.get("categories") or "").strip(),
        "journal_ref": rec.get("journal-ref"),
        "update_date": rec.get("update_date"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Load arXiv metadata into PaperSphere.")
    ap.add_argument("--input", required=True, help="Path to arxiv-metadata-oai-snapshot.json")
    ap.add_argument("--sample", type=int, default=0,
                    help="Reservoir-sample this many papers (0 = full corpus, the default)")
    ap.add_argument("--batch", type=int, default=20_000, help="SQLite insert batch size")
    args = ap.parse_args()

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    store = PaperStore(config.DB_PATH)
    store.reset()

    records = iter_records(args.input)
    if args.sample:
        print(f"Reservoir-sampling {args.sample:,} papers from {args.input} ...")
        records = iter(reservoir_sample(records, args.sample))
    else:
        print(f"Ingesting the full corpus from {args.input} ...")

    t0 = time.time()
    rowid, skipped, batch = 0, 0, []
    eda = {"primary_category": [], "categories": [], "journal_ref": [], "update_date": []}

    for rec in records:
        paper = clean(rec)
        if paper is None:
            skipped += 1
            continue
        batch.append({
            "rowid": rowid,
            "arxiv_id": paper["arxiv_id"],
            "title": paper["title"],
            "abstract": paper["abstract"],
            "authors": json.dumps(paper["authors"], ensure_ascii=False),
            "categories": paper["categories"],
            "update_date": paper["update_date"],
        })
        cats = paper["categories"].split()
        eda["primary_category"].append(cats[0] if cats else "unknown")
        eda["categories"].append(paper["categories"])
        eda["journal_ref"].append(paper["journal_ref"] or "Unavailable")
        eda["update_date"].append(paper["update_date"])
        rowid += 1

        if len(batch) >= args.batch:
            store.insert_many(batch)
            store.commit()
            batch.clear()
            print(f"  {rowid:,} papers loaded  ({time.time() - t0:,.0f}s)", flush=True)

    if batch:
        store.insert_many(batch)
        store.commit()

    print(f"Loaded {rowid:,} papers into {config.DB_PATH} (skipped {skipped:,} without title/abstract)")

    df = pd.DataFrame(eda)
    df["definition"] = df["primary_category"].map(CATEGORY_DEFINITIONS).fillna(df["primary_category"])
    df["update_date"] = pd.to_datetime(df["update_date"], errors="coerce")
    df.to_parquet(config.EDA_PATH, index=False)
    print(f"Wrote {config.EDA_PATH}")
    print("\nNext: uv run python build_index.py")


if __name__ == "__main__":
    main()
