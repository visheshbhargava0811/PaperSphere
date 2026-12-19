"""Meta's BART (bart-large-cnn) for abstractive summarization.

Used three ways:
  * one-line summaries of each recommended paper (cached in SQLite),
  * the chatbot's streamed answers (see chat.py),
  * map-reduce summaries of full papers (see the Summarize page).

BART reads at most 1024 tokens, so long inputs are split into sentence-aligned
chunks, each chunk is summarized, and the partial summaries are summarized
again until the result fits ("map-reduce" summarization).
"""

from __future__ import annotations

import re
import threading
from typing import Iterator, Protocol

from papersphere import config

BART_MAX_TOKENS = 1024
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


class Summarizer(Protocol):
    name: str

    def summarize(self, texts: list[str], max_length: int = ..., min_length: int = ...) -> list[str]: ...

    def stream(self, text: str, max_length: int = ..., min_length: int = ...) -> Iterator[str]: ...

    def token_len(self, text: str) -> int: ...


class BartSummarizer:
    def __init__(self, model_path: str = config.SUMMARY_MODEL, device: str | None = None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self.name = str(model_path)
        self.device = device or config.get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(self.device).eval()

    def token_len(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _encode(self, texts: list[str]):
        return self.tokenizer(texts, truncation=True, max_length=BART_MAX_TOKENS,
                              padding=True, return_tensors="pt",
                              return_token_type_ids=False).to(self.device)

    def summarize(self, texts: list[str], max_length: int = 60, min_length: int = 15,
                  batch_size: int = 4) -> list[str]:
        out: list[str] = []
        for s in range(0, len(texts), batch_size):
            inputs = self._encode(texts[s:s + batch_size])
            with self._torch.no_grad():
                ids = self.model.generate(**inputs, num_beams=4, max_length=max_length,
                                          min_length=min_length, no_repeat_ngram_size=3,
                                          length_penalty=2.0, early_stopping=True)
            out.extend(t.strip() for t in self.tokenizer.batch_decode(ids, skip_special_tokens=True))
        return out

    def stream(self, text: str, max_length: int = 160, min_length: int = 40) -> Iterator[str]:
        """Yield the summary token by token as BART generates it (greedy decoding,
        since streaming does not support beam search)."""
        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**self._encode([text]), streamer=streamer, num_beams=1, do_sample=False,
                      max_length=max_length, min_length=min_length, no_repeat_ngram_size=3)

        def run():
            with self._torch.no_grad():
                self.model.generate(**kwargs)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        yield from streamer
        thread.join()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def chunk_text(text: str, summarizer: Summarizer, max_tokens: int = 900) -> list[str]:
    """Greedily pack whole sentences into chunks of at most `max_tokens` tokens."""
    chunks, current, current_len = [], [], 0
    for sent in split_sentences(text):
        n = summarizer.token_len(sent)
        if n > max_tokens:  # a giant "sentence" (tables, run-on text): hard-split by words
            words = sent.split()
            step = max(1, len(words) * max_tokens // n)
            pieces = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
        else:
            pieces = [sent]
        for piece in pieces:
            plen = summarizer.token_len(piece) if piece is not sent else n
            if current and current_len + plen > max_tokens:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            current.append(piece)
            current_len += plen
    if current:
        chunks.append(" ".join(current))
    return chunks


def map_reduce_summarize(text: str, summarizer: Summarizer, chunk_tokens: int = 900,
                         chunk_summary_len: int = 120, final_len: int = 220,
                         max_rounds: int = 4) -> tuple[str, list[str]]:
    """Summarize arbitrarily long text. Returns (final_summary, first_round_chunk_summaries)."""
    chunks = chunk_text(text, summarizer, chunk_tokens)
    if not chunks:
        return "", []
    partials = summarizer.summarize(chunks, max_length=chunk_summary_len, min_length=30)
    first_round = list(partials)
    rounds = 1
    joined = " ".join(partials)
    while summarizer.token_len(joined) > chunk_tokens and rounds < max_rounds:
        partials = summarizer.summarize(chunk_text(joined, summarizer, chunk_tokens),
                                        max_length=chunk_summary_len, min_length=30)
        joined = " ".join(partials)
        rounds += 1
    final = summarizer.summarize([joined], max_length=final_len, min_length=60)[0]
    return final, first_round


def summarize_papers(papers: list[dict], summarizer: Summarizer, store) -> list[dict]:
    """Attach a one-line BART summary to each paper, using the SQLite cache."""
    ids = [p["rowid"] for p in papers]
    cached = store.cached_summaries(ids, summarizer.name)
    missing = [p for p in papers if p["rowid"] not in cached]
    if missing:
        texts = [f"{p['title']}. {p['abstract']}" for p in missing]
        new = dict(zip((p["rowid"] for p in missing), summarizer.summarize(texts)))
        store.save_summaries(new, summarizer.name)
        cached.update(new)
    for p in papers:
        p["summary"] = cached[p["rowid"]]
    return papers
