"""Central configuration. Every setting can be overridden with an env var."""

import os
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


DATA_DIR = Path(_env("PAPERSPHERE_DATA_DIR", "data"))

# SQLite file holding paper metadata (row id == FAISS vector id) + summary cache.
DB_PATH = DATA_DIR / "papers.db"
# Small table (no abstracts) used by the Trends dashboard.
EDA_PATH = DATA_DIR / "research_papers_eda.parquet"
# FAISS index over the BERT sentence embeddings.
INDEX_PATH = DATA_DIR / "papers.faiss"
# Raw float16 embeddings written while encoding (lets a long run resume).
EMB_PATH = DATA_DIR / "embeddings.f16.npy"
EMB_PROGRESS_PATH = DATA_DIR / "embeddings.progress"
INDEX_META_PATH = DATA_DIR / "index_meta.json"

# BERT-based Sentence-Transformers encoder used for semantic search.
# all-MiniLM-L6-v2: 6-layer BERT (MiniLM-distilled), 384-dim, fast enough to
# embed all ~1.7M arXiv abstracts on a laptop. For a science-specific option use
# "sentence-transformers/allenai-specter" (SciBERT, 768-dim, ~5x slower).
EMBED_MODEL = _env("PAPERSPHERE_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Meta's BART models.
SUMMARY_MODEL = _env("PAPERSPHERE_MODEL_PATH", "./local_bart_model")  # bart-large-cnn
INTENT_MODEL = _env("PAPERSPHERE_INTENT_MODEL", "facebook/bart-large-mnli")
# "zero-shot" (BART-MNLI) or "keyword" (no model; for low-memory machines).
INTENT_MODE = _env("PAPERSPHERE_INTENT", "zero-shot")

# LLM used by the summarization tool for key-insight extraction.
#   hf     -> a local Hugging Face instruct model (default, no API key)
#   openai -> any OpenAI-compatible server (LM Studio, Ollama, vLLM, OpenAI)
LLM_BACKEND = _env("PAPERSPHERE_LLM_BACKEND", "hf")
LLM_MODEL = _env("PAPERSPHERE_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_BASE_URL = _env("PAPERSPHERE_LLM_BASE_URL", "http://localhost:1234/v1")  # LM Studio
LLM_API_KEY = _env("PAPERSPHERE_LLM_API_KEY", "not-needed")

DEVICE_OVERRIDE = os.environ.get("PAPERSPHERE_DEVICE")


def get_device() -> str:
    """Best available torch device: Apple Silicon MPS, CUDA, or CPU."""
    if DEVICE_OVERRIDE:
        return DEVICE_OVERRIDE
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
