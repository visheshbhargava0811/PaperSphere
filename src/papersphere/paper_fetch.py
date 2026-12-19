"""Get a paper's full text: from an arXiv id/URL (downloads the PDF) or an upload."""

from __future__ import annotations

import io
import re

_NEW_ID = r"\d{4}\.\d{4,5}(?:v\d+)?"
_OLD_ID = r"[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?"
_ARXIV_ID = re.compile(rf"(?:arxiv\.org/(?:abs|pdf)/)?({_NEW_ID}|{_OLD_ID})(?:\.pdf)?", re.I)
_REFERENCES = re.compile(r"\n\s*(references|bibliography|acknowledg(e)?ments?)\s*\n", re.I)


def parse_arxiv_id(text: str) -> str | None:
    m = _ARXIV_ID.search(text.strip())
    return m.group(1) if m else None


def strip_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id)


def download_arxiv_pdf(arxiv_id: str, timeout: float = 60) -> bytes:
    import requests

    resp = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=timeout,
                        headers={"User-Agent": "PaperSphere/0.2 (research summarizer)"})
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise ValueError(f"arXiv did not return a PDF for {arxiv_id!r}")
    return resp.content


def extract_pdf_text(pdf_bytes: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    return clean_paper_text(raw)


def clean_paper_text(raw: str) -> str:
    """Drop the reference list and repair PDF line-wrapping."""
    # Cut at the last References/Acknowledgements heading if it is in the back half.
    cut = [m.start() for m in _REFERENCES.finditer(raw) if m.start() > len(raw) * 0.5]
    if cut:
        raw = raw[:cut[0]]
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)   # re-join hyphenated words
    text = re.sub(r"\s*\n\s*", " ", text)          # line breaks -> spaces
    return re.sub(r"\s{2,}", " ", text).strip()
