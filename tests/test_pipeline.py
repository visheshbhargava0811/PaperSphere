import json
import sys

import faiss
import numpy as np
import pandas as pd
import pytest

from papersphere import config
from papersphere.store import PaperStore
from conftest import FakeEncoder, make_jsonl


def test_prepare_loads_full_corpus_and_skips_bad_rows(built):
    store = built["store"]
    assert store.count() == 6  # 6 good papers; missing-abstract row and broken JSON skipped
    p = store.get([0])[0]
    assert p["title"] == "Quantum error correction with surface codes"  # whitespace cleaned
    assert p["authors"] == ["Peter Shor", "Daniel Gottesman"]  # from authors_parsed
    eda = pd.read_parquet(config.EDA_PATH)
    assert len(eda) == 6
    assert set(eda["definition"]) >= {"Machine Learning", "Quantum Physics"}
    assert (eda["journal_ref"] == "Unavailable").sum() == 4


def test_prepare_reservoir_sample(data_dir, tmp_path, monkeypatch):
    import prepare_data

    src = tmp_path / "a.json"
    make_jsonl(src, extra_bad=False)
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--input", str(src), "--sample", "3"])
    prepare_data.main()
    assert PaperStore(config.DB_PATH).count() == 3


def test_reservoir_sample_is_uniformish():
    from prepare_data import reservoir_sample

    counts = np.zeros(20)
    for seed in range(2000):
        for r in reservoir_sample(iter(range(20)), 5, seed=seed):
            counts[r] += 1
    assert counts.min() > 0.8 * counts.mean()  # each item picked ~25% of the time


def test_embeddings_are_normalized_and_resume(built):
    import build_index

    emb = np.asarray(built["emb"], dtype=np.float32)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-2)
    progress = json.loads(config.EMB_PROGRESS_PATH.read_text())
    assert progress["done"] == 6

    class Exploding(FakeEncoder):
        def encode(self, *a, **k):
            raise AssertionError("should not re-encode a finished corpus")

    again = build_index.encode_corpus(built["store"], Exploding(), "fake-encoder", 4, 2)
    np.testing.assert_array_equal(np.asarray(again), np.asarray(built["emb"]))


def test_semantic_search_ranks_relevant_paper_first(built):
    hits = built["searcher"].search("surface codes for quantum error correction", k=3)
    assert hits[0]["arxiv_id"] == "2101.00001"
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]
    assert {h["arxiv_id"] for h in hits[:2]} == {"2101.00001", "2101.00004"}


def test_index_model_mismatch_is_caught(built):
    from papersphere.search import SemanticSearcher

    with pytest.raises(RuntimeError, match="Rebuild"):
        SemanticSearcher.load(built["encoder"], built["store"], config.INDEX_PATH,
                              config.INDEX_META_PATH, expected_model="some-other-model")


def test_find_researchers_aggregates_across_papers(built):
    authors = built["searcher"].find_researchers("quantum error correction surface codes thresholds",
                                                 k_authors=3, k_papers=6)
    assert authors[0].name == "Daniel Gottesman"  # on both quantum papers
    assert len(authors[0].papers) == 2
    assert "buffalo.edu" not in str(authors)


def test_ivfpq_index_builds_and_searches():
    import build_index

    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 64)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    index = build_index.build_faiss(x, "ivfpq", nlist=32, m=8)
    index.nprobe = 8
    _, ids = index.search(x[:20], 5)
    assert (ids[:, 0] == np.arange(20)).mean() > 0.5  # approximate, but mostly finds itself
    assert isinstance(index, faiss.IndexIVFPQ)
