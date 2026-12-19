"""Run the real Streamlit pages headlessly with fake models (streamlit.testing)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

from papersphere import resources
from papersphere.intent import KeywordIntent
from conftest import FakeLLM, FakeSummarizer

ROOT = os.path.dirname(os.path.dirname(__file__))


@pytest.fixture
def app_env(built, monkeypatch):
    monkeypatch.chdir(ROOT)
    summ = FakeSummarizer()
    monkeypatch.setattr(resources, "missing_artifacts", lambda: [])
    monkeypatch.setattr(resources, "store", lambda: built["store"])
    monkeypatch.setattr(resources, "searcher", lambda: built["searcher"])
    monkeypatch.setattr(resources, "summarizer", lambda: summ)
    monkeypatch.setattr(resources, "intent_classifier", lambda: KeywordIntent())
    monkeypatch.setattr(resources, "llm", lambda: FakeLLM())
    # Sidebar page links only resolve when the app is launched from Home.py, so
    # pages run in isolation get a sidebar-free setup.
    import papersphere.ui as ui
    monkeypatch.setattr(ui, "page_setup", lambda: None)
    return built


def chat(at, text):
    at.chat_input[0].set_value(text).run(timeout=30)
    assert not at.exception, at.exception
    return at


def test_home(app_env):
    at = AppTest.from_file(os.path.join(ROOT, "Home.py")).run(timeout=30)
    assert not at.exception
    assert "6 arXiv papers indexed" in at.caption[0].value


def test_explore_papers_question_researchers_unknown(app_env):
    at = AppTest.from_file(os.path.join(ROOT, "pages/Explore.py")).run(timeout=30)
    assert not at.exception

    chat(at, "Recommend papers on graph neural networks for molecules")
    assert at.expander[0].label == "Graph neural networks for molecules"
    assert any("Routed as **papers**" in c.value for c in at.caption)

    chat(at, "How do surface codes protect logical qubits?")
    md = " ".join(m.value for m in at.markdown)
    assert "surface" in md.lower()
    assert any("Based on these papers" in c.value for c in at.caption)

    chat(at, "Which researchers work on quantum error correction thresholds?")
    assert any("Daniel Gottesman" in e.label for e in at.expander)
    assert "buffalo.edu" not in " ".join(m.value for m in at.markdown)

    chat(at, "hello there")
    assert any("I'm not sure what you're looking for" in m.value for m in at.markdown)
    # history re-renders on every rerun without errors
    assert len(at.session_state["messages"]) == 8


def test_summarize_page_from_arxiv_id(app_env, monkeypatch):
    import papersphere.paper_fetch as pf

    long_text = " ".join(f"The surface code result {i} improves thresholds." for i in range(300))
    monkeypatch.setattr(pf, "download_arxiv_pdf", lambda _id: b"%PDF-fake")
    monkeypatch.setattr(pf, "extract_pdf_text", lambda _b: long_text)

    at = AppTest.from_file(os.path.join(ROOT, "pages/Summarize.py")).run(timeout=30)
    at.text_input[0].set_value("https://arxiv.org/abs/2101.00001v2").run(timeout=30)
    at.button[0].click().run(timeout=30)
    assert not at.exception, at.exception
    assert at.subheader[0].value == "Quantum error correction with surface codes"  # title from DB
    md = " ".join(m.value for m in at.markdown)
    assert "Noise destroys qubits" in md and "Surface codes" in md


def test_summarize_page_survives_llm_failure(app_env, monkeypatch):
    import papersphere.paper_fetch as pf

    class Broken:
        def chat(self, *a, **k):
            raise ConnectionError("LM Studio is not running")

    monkeypatch.setattr(resources, "llm", lambda: Broken())
    monkeypatch.setattr(pf, "download_arxiv_pdf", lambda _id: b"%PDF-fake")
    monkeypatch.setattr(pf, "extract_pdf_text", lambda _b: "Long enough text. " * 100)

    at = AppTest.from_file(os.path.join(ROOT, "pages/Summarize.py")).run(timeout=30)
    at.text_input[0].set_value("2101.00005").run(timeout=30)
    at.button[0].click().run(timeout=30)
    assert not at.exception
    assert "LM Studio is not running" in at.warning[0].value
    assert any(m.value == "#### Summary" for m in at.markdown)


def test_trends(app_env):
    at = AppTest.from_file(os.path.join(ROOT, "pages/Trends.py")).run(timeout=30)
    at.selectbox[0].select("Physics").run(timeout=30)
    assert not at.exception, at.exception
    assert "3 papers in Physics" in at.caption[0].value  # quant-ph x2 + gr-qc
