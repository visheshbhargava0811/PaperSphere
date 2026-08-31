# 🔭 PaperSphere — Research Paper Recommendation using NLP & LLMs

**PaperSphere** is an AI-powered research assistant that helps you discover and
explore academic papers more efficiently. Ask a question in plain English and it
returns the most relevant papers from the arXiv corpus — each with an
LLM-generated summary and a semantic match score — plus suggested researchers to
connect with.

Built with **Streamlit**, **scikit-learn** (TF-IDF semantic search) and a local
**BART** summarization model. Everything runs locally — **no external API keys
required**.

---

## 🎬 Demo

![PaperSphere demo — ask a question and get ranked papers with summaries](images/demo.gif)

*Ask a natural-language question → PaperSphere ranks arXiv papers by semantic
similarity and summarizes each match.*

---

## ✨ Features

- **Semantic search** — understands a natural-language query and ranks ~50k arXiv
  papers by cosine similarity over TF-IDF abstract embeddings.
- **LLM summaries** — a local BART model condenses each recommended paper into a
  one-line summary.
- **Intent routing** — classifies whether you're looking for *papers* or
  *researchers/professors* and responds accordingly.
- **Trends dashboard** — interactive Plotly charts of the research landscape
  (top sub-fields, most-published journals, activity over time).
- **Chat-style UI** — a clean Streamlit multi-page interface.

---

## 🧠 How it works

```
        user query
            │
            ▼
   ┌──────────────────┐      keyword match: papers / professors / unknown
   │ classify_intent  │──────────────────────────────────────────────┐
   └──────────────────┘                                               │
            │ papers                                                   │
            ▼                                                          ▼
   ┌──────────────────┐   ┌──────────────────┐            "please clarify"
   │  preprocess_text │   │  BART simplify   │  (lowercase, stopword removal,
   │  (NLTK)          │   │  query           │   lemmatization)
   └──────────────────┘   └──────────────────┘
            │                                                          
            ▼                                                          
   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
   │ TF-IDF transform │──▶│ cosine similarity│──▶│ top-N papers +   │
   │  (query vector)  │   │  vs. paper matrix│   │ BART summaries   │
   └──────────────────┘   └──────────────────┘   └──────────────────┘
```

The **same** `preprocess_text` pipeline is used both to build the TF-IDF matrix
offline and to vectorize live queries, so similarity scores stay consistent.

---

## 🗂️ Project structure

```
PaperSphere/
├── Home.py                    # Landing page; loads data + model into session_state
├── recommendation_engine.py   # Core NLP: preprocessing, TF-IDF search, BART summaries
├── pages/
│   ├── Explore.py             # Chat UI → paper / professor recommendations
│   ├── Trends.py              # Plotly EDA dashboards
│   └── User.py                # User profile page
├── prepare_data.py            # Builds the data artifacts from the raw arXiv snapshot
├── download_model.py          # Saves the BART summarizer to ./local_bart_model
├── fetch_data.py              # Downloads the arXiv dataset from Kaggle (kagglehub)
├── images/                    # Logos and assets
├── pyproject.toml             # uv-managed dependencies (Python ≥ 3.13)
└── README.md
```

> `data/`, `local_bart_model/`, `.venv/` and `.env` are git-ignored — they are
> large or secret and regenerated locally (see setup below).

---

## 🛠️ Tech stack

| Layer | Tools |
| --- | --- |
| UI | Streamlit, Plotly |
| Semantic search | scikit-learn `TfidfVectorizer` + cosine similarity |
| NLP preprocessing | NLTK (stopwords, tokenizer, WordNet lemmatizer) |
| Summarization | Hugging Face Transformers — `facebook/bart-large-cnn` (local) |
| Compute | PyTorch (auto-detects Apple Silicon **MPS** / CUDA / CPU) |
| Packaging | uv |

---

## 📊 Dataset

The [arXiv metadata dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv)
from Cornell University (~1.7M papers, updated weekly). PaperSphere reservoir-samples
a manageable subset (50k by default) to build the search index.

---

## 🚀 Setup (macOS / Apple Silicon)

### 1. Install dependencies

```bash
uv sync
```

### 2. Provide the data + model artifacts

These are **not committed** (large / regenerated). Build them in three steps:

```bash
# a) Download the arXiv dataset from Kaggle.
#    Put your Kaggle API token in a .env file:  KAGGLE_API_TOKEN='KGAT_xxx'
uv run python fetch_data.py          # prints the local dataset path

# b) Build research_papers.csv, the EDA csv, and the TF-IDF pickles
uv run python prepare_data.py \
    --input "<path-from-step-a>/arxiv-metadata-oai-snapshot.json" \
    --sample 50000

# c) Save the BART summarization model locally
uv run python download_model.py
```

This produces:

```
data/research_papers.csv
data/research_papers_eda_dataset.csv
data/tfidf_vectorizer.pkl
data/tfidf_matrix.pkl
local_bart_model/
```

NLTK corpora (`stopwords`, `wordnet`, `punkt`, `punkt_tab`) download automatically
on first run.

### 3. Run the app

```bash
uv run streamlit run Home.py
```

---

## 🔧 Environment variables

PaperSphere uses **no external API keys at runtime** — every model runs locally.
A Kaggle token is only needed to *download the dataset*. The runtime env vars are
optional overrides:

| Variable | Default | Purpose |
| --- | --- | --- |
| `KAGGLE_API_TOKEN` | — | Kaggle token, used only by `fetch_data.py` |
| `PAPERSPHERE_DATA_DIR` | `data` | Location of the CSV + pickle artifacts |
| `PAPERSPHERE_MODEL_PATH` | `./local_bart_model` | Path to the local BART model |
| `PAPERSPHERE_DEVICE` | auto | Force `cpu`, `mps`, or `cuda` |

> Keep your `.env` private — it's git-ignored by default.

---

## 💬 Example queries

Each query should contain a routing keyword (*paper, research, find, recommend*
for papers; *professor, researcher, expert, mentor* for people):

- "Recommend research papers on quantum computing and machine learning"
- "Find papers about deep learning for computer vision"
- "I'm looking for research on graph neural networks"
- "Which researchers work on natural language processing?"
- "Recommend articles on black holes and general relativity"

---

## 📄 License

Released for educational and research purposes. arXiv metadata is provided by
Cornell University under the terms of the Kaggle dataset.
