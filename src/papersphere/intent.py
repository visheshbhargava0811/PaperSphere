"""Route a chat message to the right handler.

Default: zero-shot classification with Meta's BART-large-MNLI. Each intent is
phrased as a hypothesis ("The user is looking for research papers ...") and
BART scores how strongly the message entails it, so no training data is needed.

Fallback (PAPERSPHERE_INTENT=keyword): whole-word keyword rules, for machines
that can't hold a second BART model in memory.
"""

from __future__ import annotations

import re

from papersphere import config

PAPERS, RESEARCHERS, QUESTION, UNKNOWN = "papers", "researchers", "question", "unknown"

LABELS = {
    PAPERS: "looking for research papers on a topic",
    RESEARCHERS: "looking for researchers, professors or experts to collaborate with",
    QUESTION: "asking a question about a scientific concept or method",
    UNKNOWN: "making small talk or asking something unrelated to research",
}
MIN_CONFIDENCE = 0.35


class ZeroShotIntent:
    def __init__(self, model: str = config.INTENT_MODEL, device: str | None = None):
        from transformers import pipeline

        self.clf = pipeline("zero-shot-classification", model=model,
                            device=device or config.get_device())
        self._label_to_intent = {v: k for k, v in LABELS.items()}

    def classify(self, message: str) -> tuple[str, float]:
        res = self.clf(message, candidate_labels=list(LABELS.values()),
                       hypothesis_template="The user is {}.")
        intent = self._label_to_intent[res["labels"][0]]
        score = float(res["scores"][0])
        if score < MIN_CONFIDENCE:
            return UNKNOWN, score
        return intent, score


_RESEARCHER = re.compile(r"\b(professors?|researchers?|faculty|experts?|mentors?|advisors?|"
                         r"collaborat\w*|who works?|who is working)\b", re.I)
_QUESTION = re.compile(r"^\s*(what|how|why|when|which|explain|describe|define|is|are|can|does|do)\b"
                       r"|\?\s*$", re.I)
_PAPER = re.compile(r"\b(papers?|research|stud(y|ies)|articles?|journals?|publications?|"
                    r"literature|find|recommend|search|show me)\b", re.I)


class KeywordIntent:
    """Whole-word rules. Researcher words are checked first so that
    'Which researchers work on X?' is not swallowed by the word 'research'."""

    def classify(self, message: str) -> tuple[str, float]:
        if _RESEARCHER.search(message):
            return RESEARCHERS, 1.0
        if _PAPER.search(message):
            return PAPERS, 1.0
        if _QUESTION.search(message):
            return QUESTION, 1.0
        return UNKNOWN, 0.0


def load_intent_classifier(mode: str = config.INTENT_MODE):
    return KeywordIntent() if mode == "keyword" else ZeroShotIntent()
