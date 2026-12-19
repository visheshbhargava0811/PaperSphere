"""The research chatbot: answers questions with Meta's BART, grounded in papers.

Answering is retrieve -> select -> generate:
  1. retrieve the top papers for the question with semantic search,
  2. split their abstracts into sentences and keep the ones closest to the
     question (cosine similarity of BERT embeddings), within BART's 1024-token
     input budget,
  3. BART writes an abstractive answer from those sentences, streamed token by
     token so it appears in real time.

bart-large-cnn is a summarizer, not an instruction-following model, so step 2
is what makes the answer about the question: BART only sees evidence that was
picked for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from papersphere.search import SemanticSearcher, embed
from papersphere.summarizer import Summarizer, split_sentences

NO_EVIDENCE = "I couldn't find papers relevant enough to answer that. Try rephrasing the question."


@dataclass
class Evidence:
    sentence: str
    paper_idx: int  # index into the retrieved papers list
    score: float


def select_evidence(question: str, papers: list[dict], searcher: SemanticSearcher,
                    summarizer: Summarizer, token_budget: int = 800,
                    max_sentences: int = 12) -> list[Evidence]:
    candidates: list[tuple[str, int]] = [
        (s, i) for i, p in enumerate(papers) for s in split_sentences(p["abstract"])
    ]
    if not candidates:
        return []
    vecs = embed(searcher.encoder, [question] + [s for s, _ in candidates])
    sims = vecs[1:] @ vecs[0]

    chosen: list[Evidence] = []
    used = 0
    for j in np.argsort(-sims):
        sent, idx = candidates[j]
        n = summarizer.token_len(sent)
        if used + n > token_budget:
            continue
        chosen.append(Evidence(sent, idx, float(sims[j])))
        used += n
        if len(chosen) >= max_sentences:
            break
    # Present evidence in reading order: by paper rank, then position in the abstract.
    order = {c: k for k, c in enumerate(candidates)}
    chosen.sort(key=lambda e: order[(e.sentence, e.paper_idx)])
    return chosen


def answer_question(question: str, searcher: SemanticSearcher, summarizer: Summarizer,
                    k_papers: int = 5, min_score: float = 0.2) -> tuple[Iterator[str], list[dict]]:
    """Returns (stream of answer text, the papers the answer is based on)."""
    papers = [p for p in searcher.search(question, k_papers) if p["score"] >= min_score]
    if not papers:
        return iter([NO_EVIDENCE]), []
    evidence = select_evidence(question, papers, searcher, summarizer)
    if not evidence:
        return iter([NO_EVIDENCE]), []
    used = sorted({e.paper_idx for e in evidence})
    context = " ".join(e.sentence for e in evidence)
    return summarizer.stream(context), [papers[i] for i in used]
