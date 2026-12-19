"""Embed every paper with a BERT-based Sentence-Transformers model and build a
FAISS index for semantic search.

Run after prepare_data.py:
    uv run python build_index.py                  # exact search (IndexFlatIP)
    uv run python build_index.py --index ivfpq    # compressed approximate index

Embeddings are written in chunks to a float16 memory-mapped file with a
progress marker, so an interrupted run over the full ~1.7M-paper corpus resumes
where it stopped instead of starting again.

Memory guide for 1.7M papers with the default 384-dim model:
    flat  : ~2.6 GB index, exact cosine search
    ivfpq : ~0.1 GB index, approximate (tune --nprobe for recall vs speed)
"""

import argparse
import json
import time

import numpy as np

from papersphere import config
from papersphere.search import IndexMeta, embed, load_encoder
from papersphere.store import PaperStore


def encode_corpus(store: PaperStore, encoder, model_name: str, chunk: int, batch_size: int) -> np.memmap:
    n = store.count()
    dim = encoder.get_sentence_embedding_dimension()
    if n == 0:
        raise SystemExit("No papers in the store. Run prepare_data.py first.")

    done = 0
    state = {"model": model_name, "n": n, "dim": dim}
    if config.EMB_PATH.exists() and config.EMB_PROGRESS_PATH.exists():
        prev = json.loads(config.EMB_PROGRESS_PATH.read_text())
        if {k: prev.get(k) for k in state} == state:
            done = prev["done"]
    mode = "r+" if done else "w+"
    emb = np.lib.format.open_memmap(config.EMB_PATH, mode=mode, dtype=np.float16, shape=(n, dim))
    if done:
        print(f"Resuming: {done:,}/{n:,} papers already embedded.")
    if done >= n:
        return emb

    print(f"Embedding {n - done:,} papers with {model_name} (dim={dim}) ...")
    t0, start_done = time.time(), done
    for first, texts in store.iter_texts(start=done, batch=chunk):
        emb[first:first + len(texts)] = embed(encoder, texts, batch_size=batch_size).astype(np.float16)
        emb.flush()
        done = first + len(texts)
        config.EMB_PROGRESS_PATH.write_text(json.dumps({**state, "done": done}))
        rate = (done - start_done) / max(time.time() - t0, 1e-9)
        eta = (n - done) / max(rate, 1e-9)
        print(f"  {done:,}/{n:,}  ({rate:,.0f} papers/s, ~{eta / 60:,.0f} min left)", flush=True)
    return emb


def build_faiss(emb: np.ndarray, index_type: str, nlist: int, m: int, add_chunk: int = 100_000):
    import faiss

    n, dim = emb.shape
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "ivfpq":
        if dim % m:
            raise SystemExit(f"--pq-m ({m}) must divide the embedding dim ({dim}).")
        nlist = min(nlist, max(1, n // 39))  # FAISS wants >= 39 training points per list
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)
        rng = np.random.default_rng(0)
        sample = np.sort(rng.choice(n, size=min(n, max(nlist * 39, 200_000)), replace=False))
        print(f"Training IVF-PQ (nlist={nlist}, m={m}) on {len(sample):,} vectors ...")
        index.train(np.ascontiguousarray(emb[sample], dtype=np.float32))
    else:
        raise SystemExit(f"Unknown index type {index_type!r}")

    for s in range(0, n, add_chunk):
        index.add(np.ascontiguousarray(emb[s:s + add_chunk], dtype=np.float32))
    return index


def main() -> None:
    ap = argparse.ArgumentParser(description="Build PaperSphere's semantic search index.")
    ap.add_argument("--model", default=config.EMBED_MODEL, help="Sentence-Transformers model")
    ap.add_argument("--index", choices=["flat", "ivfpq"], default="flat")
    ap.add_argument("--nlist", type=int, default=4096, help="IVF lists (ivfpq only)")
    ap.add_argument("--pq-m", type=int, default=48, help="PQ sub-quantizers (ivfpq only)")
    ap.add_argument("--nprobe", type=int, default=32, help="IVF lists searched per query")
    ap.add_argument("--chunk", type=int, default=10_000, help="papers per checkpointed chunk")
    ap.add_argument("--batch-size", type=int, default=128, help="encoder batch size")
    args = ap.parse_args()

    import faiss

    store = PaperStore(config.DB_PATH)
    encoder = load_encoder(args.model)
    emb = encode_corpus(store, encoder, args.model, args.chunk, args.batch_size)

    print(f"Building FAISS {args.index} index over {emb.shape[0]:,} vectors ...")
    index = build_faiss(emb, args.index, args.nlist, args.pq_m)
    faiss.write_index(index, str(config.INDEX_PATH))
    IndexMeta(model=args.model, n=emb.shape[0], dim=emb.shape[1], index_type=args.index,
              nprobe=args.nprobe if args.index == "ivfpq" else 0).save(config.INDEX_META_PATH)
    print(f"Wrote {config.INDEX_PATH} and {config.INDEX_META_PATH}")


if __name__ == "__main__":
    main()
