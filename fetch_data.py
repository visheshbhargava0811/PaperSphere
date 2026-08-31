"""Download the arXiv dataset from Kaggle using the token in .env, via kagglehub.

Reads KAGGLE_API_TOKEN from ./.env and prints the local path to the downloaded
dataset files (kagglehub caches under ~/.cache/kagglehub/).
"""

import os
import pathlib


def load_env(path: str = ".env") -> None:
    """Minimal .env loader (handles `KEY = 'value'` with spaces/quotes)."""
    p = pathlib.Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip("'\""))


load_env()

import kagglehub

path = kagglehub.dataset_download("Cornell-University/arxiv")
print("Path to dataset files:", path)
