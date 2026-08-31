"""Save a BART summarization model to ./local_bart_model so the app runs offline.

By default this pulls the pretrained `facebook/bart-large-cnn` (a strong general
summarizer) and saves it locally. If you have your own fine-tuned checkpoint,
point --model at it instead, or just copy your checkpoint folder to
./local_bart_model.

Usage:
    uv run python download_model.py
    uv run python download_model.py --model facebook/bart-base   # smaller/faster
"""

import argparse

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_MODEL = "facebook/bart-large-cnn"
OUT_DIR = "local_bart_model"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or local path")
    ap.add_argument("--out", default=OUT_DIR, help="Where to save the model")
    args = ap.parse_args()

    print(f"Downloading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    tokenizer.save_pretrained(args.out)
    model.save_pretrained(args.out)
    print(f"Saved to ./{args.out}")


if __name__ == "__main__":
    main()
