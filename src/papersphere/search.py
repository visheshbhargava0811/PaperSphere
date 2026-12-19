"""Semantic search: BERT sentence embeddings (Sentence Transformers) + FAISS.

Papers are embedded as "title. abstract" with an L2-normalised BERT-based
Sentence-Transformers model, so inner product == cosine similarity. Queries are
embedded with the same model and matched against the FAISS index; the matching
ids are then looked up in the SQLite metadata store.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from papersphere import config
from papersphere.store import PaperStore


class Encoder(Protocol):
    """What we need from a SentenceTransformer (lets tests pass a fake)."""

    def encode(self, sentences, batch_size: int = ..., normalize_embeddings: bool = ...,
               convert_to_numpy: bool = ..., show_progress_bar: bool = ...) -> np.ndarray: ...

    def get_sentence_embedding_dimension(self) -> int: ...


def load_encoder(model_name: str = config.EMBED_MODEL, device: str | None = None):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device or config.get_device())


def embed(encoder: Encoder, texts: list[str], batch_size: int = 64) -> np.ndarray:
    vecs = encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


@dataclass
class IndexMeta:
    model: str
    n: int
    dim: int
    index_type: str
    nprobe: int = 0

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, path: Path) -> "IndexMeta":
        return cls(**json.loads(path.read_text()))


@dataclass
class Author:
    name: str
    score: float
    papers: list[dict] = field(default_factory=list)


class SemanticSearcher:
    def __init__(self, encoder: Encoder, index, store: PaperStore, meta: IndexMeta):
        self.encoder = encoder
        self.index = index
        self.store = store
        self.meta = meta
        if meta.nprobe and hasattr(index, "nprobe"):
            index.nprobe = meta.nprobe

    @classmethod
    def load(cls, encoder: Encoder, store: PaperStore,
             index_path: Path = config.INDEX_PATH,
             meta_path: Path = config.INDEX_META_PATH,
             expected_model: str = config.EMBED_MODEL) -> "SemanticSearcher":
        import sys

        import faiss

        if sys.platform == "darwin":
            faiss.omp_set_num_threads(1)  # see papersphere/__init__.py
        meta = IndexMeta.load(meta_path)
        if meta.model != expected_model:
            raise RuntimeError(
                f"The index was built with '{meta.model}' but the app is configured for "
                f"'{expected_model}'. Rebuild with build_index.py or set PAPERSPHERE_EMBED_MODEL."
            )
        return cls(encoder, faiss.read_index(str(index_path)), store, meta)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Top-k papers for a natural-language query, each with a cosine 'score'."""
        q = embed(self.encoder, [query])
        scores, ids = self.index.search(q, k)
        hits = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
        papers = self.store.get([i for i, _ in hits])
        score_by_id = dict(hits)
        for p in papers:
            p["score"] = score_by_id[p["rowid"]]
        return papers

    def find_researchers(self, query: str, k_authors: int = 5, k_papers: int = 40) -> list[Author]:
        """Rank authors by the summed similarity of their papers to the query."""
        agg: dict[str, Author] = defaultdict(lambda: Author(name="", score=0.0))
        for paper in self.search(query, k_papers):
            for name in paper["authors"]:
                a = agg[name]
                a.name = name
                a.score += max(paper["score"], 0.0)
                a.papers.append(paper)
        ranked = sorted(agg.values(), key=lambda a: a.score, reverse=True)
        return ranked[:k_authors]
