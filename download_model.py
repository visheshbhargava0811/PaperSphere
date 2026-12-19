"""Download every model PaperSphere uses, so the app runs offline afterwards.

    uv run python download_model.py            # all models
    uv run python download_model.py --skip-llm # if you'll use LM Studio/Ollama instead

* BART-large-CNN (Meta)   -> saved to ./local_bart_model   (summaries, chatbot answers)
* BART-large-MNLI (Meta)  -> Hugging Face cache            (chat intent routing)
* Sentence-Transformers   -> Hugging Face cache            (BERT embeddings for search)
* Instruct LLM            -> Hugging Face cache            (key-insight extraction)
"""

import argparse

from papersphere import config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-model", default="facebook/bart-large-cnn")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"[1/4] {args.summary_model} -> {config.SUMMARY_MODEL}")
    AutoTokenizer.from_pretrained(args.summary_model).save_pretrained(config.SUMMARY_MODEL)
    AutoModelForSeq2SeqLM.from_pretrained(args.summary_model).save_pretrained(config.SUMMARY_MODEL)

    print(f"[2/4] {config.INTENT_MODEL}")
    snapshot_download(config.INTENT_MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])

    print(f"[3/4] {config.EMBED_MODEL}")
    from sentence_transformers import SentenceTransformer
    SentenceTransformer(config.EMBED_MODEL, device="cpu")

    if not args.skip_llm:
        print(f"[4/4] {config.LLM_MODEL}")
        snapshot_download(config.LLM_MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print("All models downloaded.")


if __name__ == "__main__":
    main()
