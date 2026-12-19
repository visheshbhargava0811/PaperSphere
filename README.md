# 🔭 PaperSphere: Research Paper Recommendation with BERT, BART & LLMs

**PaperSphere** is an AI research assistant over the arXiv corpus. The pipeline
ingests the full arXiv metadata dump (~1.7 million papers); the demo below runs
on a 20,000-paper random sample (see [Corpus size](#-corpus-size)). It has three
parts:

1. **Paper recommendation engine**: semantic search with **BERT sentence
   embeddings** (Sentence Transformers) and a **FAISS** index over every arXiv
   abstract.
2. **Research chatbot**: built on **Meta's BART**. BART-large-MNLI routes each
   message (find papers / answer a question / find researchers) and
   BART-large-CNN writes grounded answers, streamed in real time.
3. **Summarization tool**: condenses a full paper (PDF or arXiv link) with BART
   map-reduce summarization, then an **LLM** extracts the key insights (problem,
   approach, key results, limitations).

All of it runs in a multi-page **Streamlit** app, plus a Plotly trends dashboard.
Every model runs locally, and **no API keys are needed**.

---

## 🎬 Demo

![PaperSphere demo](images/demo.gif)

---

## 📊 Results: BERT embeddings vs TF-IDF

Known-item retrieval benchmark (`evaluate.py`): each query is a paper's **title**,
the documents are **abstracts only**, and the one correct answer is that paper's
abstract. 1,000 queries against 20,000 abstracts:

| Method | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| TF-IDF (sklearn, sublinear tf) | 0.797 | 0.917 | 0.943 | 0.848 |
| **BERT embeddings** (all-MiniLM-L6-v2) | **0.842** | **0.938** | **0.957** | **0.884** |

BERT embeddings cut rank-1 misses from 20.3% to 15.8%, **about 22% fewer
misses**. Titles share many exact words with their abstracts, which favors
TF-IDF, so this setup likely *understates* the gap for natural-language queries.
Single seed (7), 20k-paper sample; numbers will be lower on the full corpus
(more distractors).

---

## 🧠 How it works

### Offline: build the index once

```
arxiv-metadata-oai-snapshot.json (~4 GB, ~1.7M JSON lines)
        │  prepare_data.py: stream line by line, clean, parse authors
        ▼
data/papers.db  (SQLite: title, abstract, authors, ...; rowid == vector id)
        │  build_index.py: "title. abstract" → BERT sentence embedding
        │  (all-MiniLM-L6-v2, 384-d, L2-normalised), checkpointed per 10k papers
        ▼
data/papers.faiss  (IndexFlatIP = exact cosine, or IVF-PQ = compressed)
```

### Online: per chat message

```
message ──▶ BART-large-MNLI zero-shot intent
              │
   ┌──────────┼─────────────────────┬────────────────────────┐
   ▼ papers                ▼ question                  ▼ researchers
 embed query → FAISS     retrieve top papers →       retrieve top 40 papers →
 top-5 → BART one-line   pick question-relevant      rank authors by summed
 summaries (cached)      sentences (BERT cosine,     similarity of their papers
                         ≤ BART's 1024-token input)
                         → BART streams the answer
                           + cites source papers
```

### Summarization tool

```
arXiv link / PDF ─▶ pypdf text (references dropped)
                 ─▶ sentence-aligned chunks of ≤ 900 BART tokens
                 ─▶ BART summarizes each chunk (map) → summarize the summaries (reduce)
                 ─▶ LLM reads the section summaries → Problem / Approach / Key results / Limitations
```

---

## ✨ Design decisions

| Decision | Why |
| --- | --- |
| **BERT sentence embeddings** instead of TF-IDF | Titles and abstracts describe the same idea in different words ("LLM" vs "large language model"); dense embeddings match meaning, not exact tokens. `evaluate.py` measures the gap. |
| **all-MiniLM-L6-v2** as the default encoder | A 6-layer BERT (MiniLM-distilled) trained with contrastive learning on 1B+ sentence pairs. It's small enough to embed all ~1.7M abstracts on a laptop. Set `PAPERSPHERE_EMBED_MODEL=sentence-transformers/allenai-specter` for SciBERT-based embeddings (768-d, slower). |
| **FAISS** `IndexFlatIP` by default | Vectors are normalised, so inner product = cosine. Exact search over 1.7M × 384 floats (~2.6 GB) is fast on CPU. `--index ivfpq` compresses to ~0.1 GB with approximate search. |
| **SQLite for metadata** | 1.7M abstracts in pandas would need several GB of RAM. SQLite returns just the top-k rows by id, and also caches BART summaries. |
| **Streamed, checkpointed ingestion** | The 4 GB snapshot is never loaded whole. Embeddings go to a memory-mapped file with a progress marker, so an interrupted run resumes. |
| **BART-MNLI zero-shot routing** | Classifies intent without training data, so "Which **research**ers…" is routed correctly. Keyword routing is still available (`PAPERSPHERE_INTENT=keyword`). |
| **Retrieve → select → generate** for chat answers | bart-large-cnn is a summarizer, not an instruction follower. Picking only the sentences closest to the question keeps the answer on topic and grounded in real papers. |
| **Map-reduce summarization** | BART reads at most 1024 tokens. A full paper is chunked, summarized per chunk, then summarized again. |
| **Pluggable LLM** for key insights | A local Hugging Face instruct model by default (Qwen2.5-1.5B-Instruct), or any OpenAI-compatible server (LM Studio, Ollama, vLLM). |

---

## 🗂️ Project structure

```
PaperSphere/
├── Home.py                     # Landing page
├── pages/
│   ├── Explore.py              # Research chatbot: papers, answers, researchers
│   ├── Summarize.py            # Summarization tool (BART + LLM key insights)
│   ├── Trends.py               # Plotly dashboards per research field
│   └── User.py                 # Profile page
├── src/papersphere/
│   ├── config.py               # All settings (env-overridable)
│   ├── store.py                # SQLite metadata store + summary cache
│   ├── search.py               # BERT embeddings + FAISS semantic search, author ranking
│   ├── intent.py               # BART-MNLI zero-shot / keyword intent routing
│   ├── chat.py                 # Evidence selection + streamed BART answers
│   ├── summarizer.py           # BART summaries, chunking, map-reduce
│   ├── insights.py             # LLM key-insight extraction (HF or OpenAI-compatible)
│   ├── paper_fetch.py          # arXiv PDF download + text extraction
│   ├── resources.py            # Cached model/index loading for Streamlit
│   └── ui.py / categories.py
├── fetch_data.py               # Download the arXiv snapshot from Kaggle
├── prepare_data.py             # Snapshot → SQLite + trends table
├── build_index.py              # Embeddings → FAISS index
├── download_model.py           # Download all models for offline use
├── evaluate.py                 # TF-IDF vs BERT retrieval benchmark
└── tests/                      # pytest suite (fake + tiny real models)
```

---

## 🛠️ Tech stack

| Layer | Tools |
| --- | --- |
| Semantic search | Sentence Transformers (BERT), FAISS |
| Chatbot | Meta BART-large-MNLI (intent), BART-large-CNN (answers) |
| Summarization | BART-large-CNN (map-reduce) + LLM (Qwen2.5-Instruct / any OpenAI-compatible) |
| Models runtime | Hugging Face Transformers, PyTorch (MPS / CUDA / CPU auto-detect) |
| Data | arXiv metadata (Kaggle), SQLite, Parquet, pypdf |
| UI | Streamlit, Plotly |
| Packaging / tests | uv, pytest |

---

## 🚀 Setup

```bash
uv sync                                  # 1. dependencies
uv run python download_model.py          # 2. all models (~5 GB); add --skip-llm if using LM Studio

# 3. data: put KAGGLE_API_TOKEN='...' in .env, then
uv run python fetch_data.py              #    prints the dataset path
uv run python prepare_data.py --input "<path>/arxiv-metadata-oai-snapshot.json"
uv run python build_index.py             # 4. embed all papers + build FAISS (prints rate and ETA)

uv run streamlit run Home.py             # 5. run
```

### 📦 Corpus size

The demo index is built on a **20,000-paper uniform random sample**:

```bash
uv run python prepare_data.py --input "<path>/arxiv-metadata-oai-snapshot.json" --sample 20000
```

Leaving out `--sample` ingests the **full ~1.7M-paper corpus**. The code path is
the same; only time and disk change. On a MacBook Air (M-series, MPS) the 20k
build took 5–10 minutes end to end, and embedding scales linearly, so the full
corpus is roughly 85× that: several hours. `build_index.py` prints throughput
and time remaining, checkpoints every 10k papers, and resumes if interrupted.
At full size, the flat index is ~2.6 GB; `--index ivfpq` shrinks it to ~0.1 GB.

Optional benchmark and tests:

```bash
uv run python evaluate.py      # TF-IDF vs BERT: Recall@1/5/10, MRR@10 → data/eval_results.json
uv run pytest
```

### macOS note

`faiss-cpu`, `torch` and `scikit-learn` each ship their own OpenMP runtime
(`libomp.dylib`). With two loaded in one process, macOS segfaults on the first
FAISS search. `papersphere/__init__.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` and
single-threaded OpenMP on macOS before anything else loads, so this is handled
automatically.

---

## 🔧 Configuration (env vars)

| Variable | Default | Purpose |
| --- | --- | --- |
| `PAPERSPHERE_DATA_DIR` | `data` | SQLite, FAISS, parquet artifacts |
| `PAPERSPHERE_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Search encoder (rebuild the index after changing) |
| `PAPERSPHERE_MODEL_PATH` | `./local_bart_model` | BART-large-CNN location |
| `PAPERSPHERE_INTENT_MODEL` | `facebook/bart-large-mnli` | Zero-shot intent model |
| `PAPERSPHERE_INTENT` | `zero-shot` | `keyword` to skip loading BART-MNLI (saves ~1.6 GB RAM) |
| `PAPERSPHERE_LLM_BACKEND` | `hf` | `openai` for LM Studio / Ollama / vLLM / OpenAI |
| `PAPERSPHERE_LLM_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | LLM for key insights |
| `PAPERSPHERE_LLM_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible endpoint (LM Studio default) |
| `PAPERSPHERE_LLM_API_KEY` | `not-needed` | Only for hosted endpoints |
| `PAPERSPHERE_DEVICE` | auto | Force `cpu`, `mps` or `cuda` |
| `KAGGLE_API_TOKEN` | — | Only for `fetch_data.py` |

---

## 💬 Example messages

- "Recommend papers on graph neural networks for drug discovery" → **papers**
- "How does contrastive learning work?" → **answer** with source papers
- "Which researchers work on quantum error correction?" → **researchers**
- Summarize page: `https://arxiv.org/abs/1706.03762` → summary + key insights

---

## 📄 License

Released for educational and research purposes. arXiv metadata is provided by
Cornell University under the terms of the Kaggle dataset.
