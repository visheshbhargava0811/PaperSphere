"""Models and indexes, loaded once per Streamlit server process and shared by
every session and page (st.cache_resource), instead of per-session state."""

import streamlit as st

from papersphere import config


def missing_artifacts() -> list[str]:
    needed = [config.DB_PATH, config.INDEX_PATH, config.INDEX_META_PATH]
    return [str(p) for p in needed if not p.exists()]


@st.cache_resource(show_spinner="Opening the paper database...")
def store():
    from papersphere.store import PaperStore

    return PaperStore(config.DB_PATH)


@st.cache_resource(show_spinner="Loading the BERT sentence encoder...")
def encoder():
    from papersphere.search import load_encoder

    return load_encoder()


@st.cache_resource(show_spinner="Loading the FAISS index...")
def searcher():
    from papersphere.search import SemanticSearcher

    return SemanticSearcher.load(encoder(), store())


@st.cache_resource(show_spinner="Loading BART summarizer...")
def summarizer():
    from papersphere.summarizer import BartSummarizer

    return BartSummarizer()


@st.cache_resource(show_spinner="Loading BART intent classifier...")
def intent_classifier():
    from papersphere.intent import load_intent_classifier

    return load_intent_classifier()


@st.cache_resource(show_spinner="Loading the LLM...")
def llm():
    from papersphere.insights import load_llm

    return load_llm()
