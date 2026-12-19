import numpy as np
import pytest

from conftest import FakeLLM, FakeSummarizer


@pytest.mark.parametrize("msg,expected", [
    ("Which researchers work on natural language processing?", "researchers"),  # old bug: went to papers
    ("Find a professor who works on robotics", "researchers"),                  # old bug: went to papers
    ("Recommend research papers on quantum computing", "papers"),
    ("I'm looking for studies on graph neural networks", "papers"),
    ("How does contrastive learning work?", "question"),
    ("What is a surface code?", "question"),
    ("hello there", "unknown"),
])
def test_keyword_intent(msg, expected):
    from papersphere.intent import KeywordIntent

    assert KeywordIntent().classify(msg)[0] == expected


def test_chunk_text_respects_budget_and_keeps_all_text():
    from papersphere.summarizer import chunk_text

    s = FakeSummarizer()
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(200))
    chunks = chunk_text(text, s, max_tokens=50)
    assert all(s.token_len(c) <= 50 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_chunk_text_splits_giant_sentence():
    from papersphere.summarizer import chunk_text

    s = FakeSummarizer()
    giant = " ".join(["word"] * 500)
    chunks = chunk_text(giant, s, max_tokens=100)
    assert len(chunks) >= 5 and all(s.token_len(c) <= 100 for c in chunks)


def test_map_reduce_handles_long_documents():
    from papersphere.summarizer import map_reduce_summarize

    s = FakeSummarizer()
    text = " ".join(f"Finding {i} shows that method {i} works well." for i in range(2000))
    final, partials = map_reduce_summarize(text, s, chunk_tokens=200, chunk_summary_len=120)
    assert final and len(partials) > 10
    assert s.token_len(final) < 200


def test_summaries_are_cached(built):
    from papersphere.summarizer import summarize_papers

    s = FakeSummarizer()
    papers = built["searcher"].search("graph neural networks molecules", k=3)
    summarize_papers(papers, s, built["store"])
    assert s.calls == 3 and all(p["summary"] for p in papers)
    summarize_papers(built["searcher"].search("graph neural networks molecules", k=3), s, built["store"])
    assert s.calls == 3  # second time served from SQLite


def test_answer_uses_only_relevant_evidence_within_budget(built):
    from papersphere.chat import answer_question, select_evidence

    s = FakeSummarizer()
    q = "How do surface codes enable quantum error correction?"
    papers = built["searcher"].search(q, k=5)
    ev = select_evidence(q, papers, built["searcher"], s, token_budget=40)
    assert sum(s.token_len(e.sentence) for e in ev) <= 40
    assert all("surface" in e.sentence.lower() or "quantum" in e.sentence.lower() for e in ev[:2])

    stream, sources = answer_question(q, built["searcher"], s)
    text = "".join(stream)
    assert text.strip()
    assert sources and sources[0]["arxiv_id"] in {"2101.00001", "2101.00004"}


def test_answer_with_no_relevant_papers(built):
    from papersphere.chat import NO_EVIDENCE, answer_question

    stream, sources = answer_question("zz qq xx", built["searcher"], FakeSummarizer())
    assert "".join(stream) == NO_EVIDENCE and sources == []


@pytest.mark.parametrize("reply", [
    FakeLLM().chat("", ""),
    "### Problem\n- a\n### Approach\n- b\n### Key results\n- c\n### Limitations\n- d",
])
def test_parse_insights_variants(reply):
    from papersphere.insights import SECTIONS, parse_insights

    out = parse_insights(reply)
    assert list(out) == SECTIONS
    assert all(out[k].startswith("-") for k in SECTIONS)


def test_parse_insights_unformatted_reply_is_kept():
    from papersphere.insights import parse_insights

    assert parse_insights("Just some prose.")["Problem"] == "Just some prose."


def test_build_prompt_caps_length():
    from papersphere.insights import MAX_INPUT_CHARS, build_prompt

    prompt = build_prompt("T", ["x" * 1000] * 50)
    assert len(prompt) < MAX_INPUT_CHARS + 1500


@pytest.mark.parametrize("s,expected", [
    ("1706.03762", "1706.03762"),
    ("https://arxiv.org/abs/1706.03762v5", "1706.03762v5"),
    ("https://arxiv.org/pdf/2101.00001.pdf", "2101.00001"),
    ("hep-th/9901001", "hep-th/9901001"),
    ("not an id", None),
])
def test_parse_arxiv_id(s, expected):
    from papersphere.paper_fetch import parse_arxiv_id

    assert parse_arxiv_id(s) == expected


def test_clean_paper_text_drops_references_and_fixes_hyphens():
    from papersphere.paper_fetch import clean_paper_text

    body = "Intro text about exper-\niments.\n" + ("Body sentence. " * 50)
    raw = body + "\nReferences\n[1] Someone. A paper. 2020.\n"
    out = clean_paper_text(raw)
    assert "experiments" in out and "[1] Someone" not in out


def test_extract_pdf_text_roundtrip():
    from pypdf import PdfWriter

    from papersphere.paper_fetch import extract_pdf_text
    import io

    w = PdfWriter()
    w.add_blank_page(200, 200)
    buf = io.BytesIO()
    w.write(buf)
    assert extract_pdf_text(buf.getvalue()) == ""


def test_eval_metrics():
    from evaluate import metrics, top_k

    scores = np.array([[0.9, 0.1, 0.5], [0.2, 0.3, 0.8], [0.7, 0.6, 0.1]])
    ranked = np.concatenate([top_k(scores, 2), np.zeros((3, 8), dtype=int) - 1], axis=1)
    m = metrics(ranked, np.array([0, 1, 1]))
    assert m["recall@1"] == pytest.approx(1 / 3)
    assert m["recall@5"] == pytest.approx(1.0)
    assert m["mrr@10"] == pytest.approx((1 + 0.5 + 0.5) / 3)


def test_eval_run_compares_both_methods(built):
    from evaluate import run

    papers = built["store"].get(list(range(6)))
    res = run([p["title"] for p in papers], [p["abstract"] for p in papers], np.arange(6),
              built["encoder"])
    assert set(res) == {"tfidf", "bert_embeddings"}
    assert 0 <= res["bert_embeddings"]["mrr@10"] <= 1
