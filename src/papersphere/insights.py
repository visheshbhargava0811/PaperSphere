"""Key-insight extraction with an LLM, for the summarization tool.

BART condenses the paper (map-reduce over the full text); an instruction-tuned
LLM then reads those condensed sections and pulls out structured insights:
problem, approach, key results and limitations.

Two interchangeable backends:
  * HFChatLLM: a local Hugging Face instruct model (default Qwen2.5-1.5B-Instruct),
    runs offline, no API key.
  * OpenAIChatLLM: any OpenAI-compatible /chat/completions server: LM Studio,
    Ollama, vLLM, or OpenAI itself.
"""

from __future__ import annotations

import re
from typing import Protocol

from papersphere import config

SECTIONS = ["Problem", "Approach", "Key results", "Limitations"]

SYSTEM_PROMPT = (
    "You are a careful research assistant. You extract key insights from research papers. "
    "Use only information present in the text you are given; never invent numbers or claims."
)

USER_TEMPLATE = """Paper: {title}

Condensed sections of the paper, in order:
{sections}

Extract the key insights. Reply in markdown using exactly these headings, in this order:
### Problem
### Approach
### Key results
### Limitations
Under each heading write 1-3 short bullet points. If the text does not mention something, write "- Not stated in the paper." under that heading."""

MAX_INPUT_CHARS = 8_000


class ChatLLM(Protocol):
    name: str

    def chat(self, system: str, user: str, max_new_tokens: int = ...) -> str: ...


class HFChatLLM:
    def __init__(self, model: str = config.LLM_MODEL, device: str | None = None):
        from transformers import pipeline

        self.name = model
        self.pipe = pipeline("text-generation", model=model, device=device or config.get_device(),
                             torch_dtype="auto")

    def chat(self, system: str, user: str, max_new_tokens: int = 450) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = self.pipe(messages, max_new_tokens=max_new_tokens, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()


class OpenAIChatLLM:
    def __init__(self, model: str = config.LLM_MODEL, base_url: str = config.LLM_BASE_URL,
                 api_key: str = config.LLM_API_KEY, timeout: float = 120):
        self.name = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout

    def chat(self, system: str, user: str, max_new_tokens: int = 450) -> str:
        import requests

        resp = requests.post(self.url, headers=self.headers, timeout=self.timeout, json={
            "model": self.name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.1,
            "max_tokens": max_new_tokens,
        })
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def load_llm(backend: str = config.LLM_BACKEND) -> ChatLLM:
    return OpenAIChatLLM() if backend == "openai" else HFChatLLM()


def build_prompt(title: str, chunk_summaries: list[str]) -> str:
    sections, used = [], 0
    for i, s in enumerate(chunk_summaries, 1):
        line = f"[{i}] {s}"
        if used + len(line) > MAX_INPUT_CHARS:
            break
        sections.append(line)
        used += len(line)
    return USER_TEMPLATE.format(title=title or "(untitled)", sections="\n".join(sections))


def parse_insights(text: str) -> dict[str, str]:
    """Split the LLM reply into its four sections. Tolerates '##', '**Problem**',
    'Problem:' and similar variations that small models produce."""
    names = "|".join(re.escape(s) for s in SECTIONS)
    pattern = re.compile(rf"^\s*(?:#+\s*|\*\*)?({names})(?:\*\*)?\s*:?\s*(?:\*\*)?\s*$", re.I | re.M)
    matches = list(pattern.finditer(text))
    out = {s: "" for s in SECTIONS}
    for m, nxt in zip(matches, matches[1:] + [None]):
        key = next(s for s in SECTIONS if s.lower() == m.group(1).lower())
        body = text[m.end(): nxt.start() if nxt else len(text)].strip()
        out[key] = body
    if not matches:  # model ignored the format; keep everything rather than lose it
        out[SECTIONS[0]] = text.strip()
    return out


def extract_insights(llm: ChatLLM, title: str, chunk_summaries: list[str]) -> dict[str, str]:
    return parse_insights(llm.chat(SYSTEM_PROMPT, build_prompt(title, chunk_summaries)))
