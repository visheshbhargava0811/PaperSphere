"""PaperSphere: semantic research-paper search, a BART research chatbot and an
LLM summarization tool over the arXiv corpus."""

import os as _os
import sys as _sys

if _sys.platform == "darwin":
    # faiss-cpu, torch and scikit-learn each bundle their own OpenMP runtime
    # (libomp.dylib). Two runtimes in one process segfault on macOS as soon as
    # FAISS runs a parallel search after torch has started, so allow the
    # duplicate and keep OpenMP single-threaded. Must run before torch/faiss load.
    _os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    _os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.2.0"


def main() -> None:
    print("Run the app with:  uv run streamlit run Home.py")
