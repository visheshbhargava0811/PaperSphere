"""Benchmark retrieval: TF-IDF baseline vs BERT sentence embeddings.

Known-item retrieval on arXiv: each query is a paper's TITLE, the documents are
ABSTRACTS only (titles are left out of the documents so the match isn't a
trivial string overlap), and the one correct answer is that paper's abstract.
A title and its abstract usually describe the same idea in different words,
which is exactly the vocabulary-mismatch case where keyword matching struggles.

Usage:
    uv run python evaluate.py                       # 20k-paper corpus, 1k queries
    uv run python evaluate.py --corpus 50000 --queries 2000

Writes data/eval_results.json and prints Recall@k and MRR@10 for both methods.
"""

import argparse
import json
import random
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from papersphere import config
from papersphere.search import embed, load_encoder
from papersphere.store import PaperStore

KS = (1, 5, 10)


def metrics(ranked: np.ndarray, targets: np.ndarray) -> dict:
    """ranked: (n_queries, >=10) doc indices; targets: (n_queries,) correct doc index."""
    hits = ranked[:, :max(KS)] == targets[:, None]
    out = {f"recall@{k}": float(hits[:, :k].any(axis=1).mean()) for k in KS}
    first = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, 0)
    out["mrr@10"] = float(np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0).mean())
    return out


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= scores.shape[1]:
        return np.argsort(-scores, axis=1)
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def run(titles: list[str], abstracts: list[str], q_idx: np.ndarray, encoder) -> dict:
    queries = [titles[i] for i in q_idx]
    results = {}

    t0 = time.time()
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=50_000)
    docs = vec.fit_transform(abstracts)
    scores = (vec.transform(queries) @ docs.T).toarray()
    results["tfidf"] = metrics(top_k(scores, 10), q_idx) | {"seconds": round(time.time() - t0, 1)}

    t0 = time.time()
    d = embed(encoder, abstracts, batch_size=128)
    q = embed(encoder, queries, batch_size=128)
    results["bert_embeddings"] = metrics(top_k(q @ d.T, 10), q_idx) | {"seconds": round(time.time() - t0, 1)}
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=int, default=20_000)
    ap.add_argument("--queries", type=int, default=1_000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    store = PaperStore(config.DB_PATH)
    n = store.count()
    rng = random.Random(args.seed)
    ids = sorted(rng.sample(range(n), min(args.corpus, n)))
    papers = store.get(ids)
    titles = [p["title"] for p in papers]
    abstracts = [p["abstract"] for p in papers]
    q_idx = np.array(sorted(rng.sample(range(len(papers)), min(args.queries, len(papers)))))

    print(f"Corpus: {len(papers):,} abstracts | queries: {len(q_idx):,} titles | model: {config.EMBED_MODEL}")
    results = run(titles, abstracts, q_idx, load_encoder())
    results["setup"] = {"corpus": len(papers), "queries": int(len(q_idx)), "model": config.EMBED_MODEL,
                        "seed": args.seed}

    print(f"\n{'method':<18}" + "".join(f"{m:>11}" for m in ["recall@1", "recall@5", "recall@10", "mrr@10"]))
    for name in ("tfidf", "bert_embeddings"):
        r = results[name]
        print(f"{name:<18}" + "".join(f"{r[m]:>11.3f}" for m in ["recall@1", "recall@5", "recall@10", "mrr@10"]))
    out = config.DATA_DIR / "eval_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
