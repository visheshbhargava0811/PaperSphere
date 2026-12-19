"""Test fixtures. Real models are swapped for small deterministic fakes so the
whole pipeline (prepare -> embed -> FAISS -> search -> chat -> summarize) runs
in seconds without downloading anything."""

import hashlib
import json
import re
import sys

import numpy as np
import pytest

from papersphere import config

PAPERS = [
    ("2101.00001", "Quantum error correction with surface codes",
     "We study quantum error correction using surface codes. Logical qubits are protected from noise. "
     "Our decoder improves the error threshold of surface codes.",
     [["Shor", "Peter", ""], ["Gottesman", "Daniel", ""]], "quant-ph", "Phys. Rev. A 90, 1 (2014)"),
    ("2101.00002", "Graph neural networks for molecules",
     "Graph neural networks learn representations of molecules. Message passing aggregates neighbor features. "
     "We predict molecular properties with graph neural networks.",
     [["Kipf", "Thomas", ""], ["Welling", "Max", ""]], "cs.LG", None),
    ("2101.00003", "Attention is what transformers need",
     "Transformers use self attention instead of recurrence. Attention weights relate every token to every "
     "other token. Transformers achieve strong translation results.",
     [["Vaswani", "Ashish", ""]], "cs.CL", None),
    ("2101.00004", "Fault tolerant quantum computing thresholds",
     "Fault tolerant quantum computing requires error rates below a threshold. Quantum error correction "
     "codes make this possible. We estimate thresholds for surface codes.",
     [["Gottesman", "Daniel", ""], ["Preskill", "John", ""]], "quant-ph", "Phys. Rev. Lett. 1, 2 (2015)"),
    ("2101.00005", "Black hole thermodynamics",
     "Black holes have entropy proportional to horizon area. Hawking radiation makes black holes evaporate.",
     [["Hawking", "Stephen", ""]], "gr-qc", None),
    ("2101.00006", "Portfolio optimization with risk constraints",
     "We optimize portfolios under risk constraints. Mean variance optimization balances return and risk.",
     [["Markowitz", "Harry", ""]], "q-fin.PM", None),
]


def make_jsonl(path, extra_bad=True):
    with open(path, "w") as f:
        for pid, title, abstract, authors, cats, jref in PAPERS:
            f.write(json.dumps({"id": pid, "title": "  " + title + "\n", "abstract": abstract,
                                "authors": ", ".join(f"{a[1]} {a[0]}" for a in authors),
                                "authors_parsed": authors, "categories": cats,
                                "journal-ref": jref, "update_date": "2021-01-0" + pid[-1]}) + "\n")
        if extra_bad:
            f.write(json.dumps({"id": "bad", "title": "No abstract", "abstract": None}) + "\n")
            f.write("{not json\n")


class FakeEncoder:
    """Hashed bag-of-words vectors: similar wording -> similar vectors."""

    dim = 128

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, sentences, batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
               show_progress_bar=False):
        out = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for i, s in enumerate(sentences):
            for w in re.findall(r"[a-z]+", s.lower()):
                if len(w) > 3:
                    h = int(hashlib.md5(w.rstrip("s").encode()).hexdigest(), 16)
                    out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class FakeSummarizer:
    name = "fake-bart"

    def __init__(self):
        self.calls = 0

    def token_len(self, text):
        return len(text.split())

    def summarize(self, texts, max_length=60, min_length=15, batch_size=4):
        self.calls += len(texts)
        return [" ".join(t.split()[: max(5, max_length // 4)]) for t in texts]

    def stream(self, text, max_length=160, min_length=40):
        for w in text.split()[:30]:
            yield w + " "


class FakeLLM:
    name = "fake-llm"

    def chat(self, system, user, max_new_tokens=450):
        return ("**Problem:**\n- Noise destroys qubits.\n\n## Approach\n- Surface codes.\n\n"
                "### Key results\n- Higher threshold.\n\nLimitations\n- Not stated in the paper.")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    for name, filename in [("DB_PATH", "papers.db"), ("EDA_PATH", "research_papers_eda.parquet"),
                           ("INDEX_PATH", "papers.faiss"), ("EMB_PATH", "embeddings.f16.npy"),
                           ("EMB_PROGRESS_PATH", "embeddings.progress"),
                           ("INDEX_META_PATH", "index_meta.json")]:
        monkeypatch.setattr(config, name, d / filename)
    monkeypatch.setattr(config, "DATA_DIR", d)
    monkeypatch.setattr(config, "EMBED_MODEL", "fake-encoder")
    return d


@pytest.fixture
def built(data_dir, tmp_path, monkeypatch):
    """Prepared store + FAISS index built with the fake encoder."""
    import build_index
    import prepare_data
    from papersphere.search import IndexMeta, SemanticSearcher
    from papersphere.store import PaperStore

    src = tmp_path / "arxiv.json"
    make_jsonl(src)
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--input", str(src)])
    prepare_data.main()

    store = PaperStore(config.DB_PATH)
    enc = FakeEncoder()
    emb = build_index.encode_corpus(store, enc, "fake-encoder", chunk=4, batch_size=2)
    import faiss
    index = build_index.build_faiss(np.asarray(emb), "flat", 16, 8)
    faiss.write_index(index, str(config.INDEX_PATH))
    IndexMeta("fake-encoder", emb.shape[0], emb.shape[1], "flat").save(config.INDEX_META_PATH)
    searcher = SemanticSearcher.load(enc, store, config.INDEX_PATH, config.INDEX_META_PATH,
                                     expected_model="fake-encoder")
    return {"store": store, "encoder": enc, "searcher": searcher, "emb": emb}
