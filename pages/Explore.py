"""Research chatbot: semantic paper search, researcher discovery, and BART answers."""

import streamlit as st

from papersphere import resources
from papersphere.chat import answer_question
from papersphere.intent import PAPERS, QUESTION, RESEARCHERS
from papersphere.summarizer import summarize_papers
from papersphere.ui import arxiv_url, authors_line, page_setup, require_index

page_setup()
require_index()

CLARIFY = (
    "I'm not sure what you're looking for. I can:\n"
    "1. **Find papers**: *\"Recommend papers on graph neural networks\"*\n"
    "2. **Answer a research question**: *\"How does contrastive learning work?\"*\n"
    "3. **Find researchers**: *\"Who works on quantum error correction?\"*"
)


def open_in_summarizer(arxiv_id: str) -> None:
    st.session_state["summarize_target"] = arxiv_id
    st.switch_page("pages/Summarize.py")


def render_paper(p: dict, key: str, show_summary: bool = True) -> None:
    with st.expander(p["title"]):
        col1, col2 = st.columns([0.7, 0.3])
        with col1:
            st.caption(authors_line(p["authors"]))
            if show_summary and p.get("summary"):
                st.markdown("**Summary**")
                st.markdown(f"*{p['summary']}*")
        with col2:
            st.metric(label="Match", value=f"{p['score'] * 100:.1f}%", border=True)
        st.markdown("**Abstract**")
        st.markdown(p["abstract"])
        url = arxiv_url(p.get("arxiv_id"))
        if url:
            c1, c2 = st.columns(2)
            c1.link_button("Open on arXiv", url, use_container_width=True)
            if c2.button("Key insights", key=f"sum-{key}", use_container_width=True):
                open_in_summarizer(p["arxiv_id"])


def render(msg: dict, n: int) -> None:
    kind = msg["kind"]
    if kind == "text":
        st.markdown(msg["text"])
    elif kind == "papers":
        st.write("Here are your best matches:")
        for i, p in enumerate(msg["papers"]):
            render_paper(p, f"{n}-{i}")
    elif kind == "answer":
        st.markdown(msg["text"])
        if msg["papers"]:
            st.caption("Based on these papers:")
            for i, p in enumerate(msg["papers"]):
                render_paper(p, f"{n}-{i}", show_summary=False)
    elif kind == "researchers":
        st.write("Researchers whose work best matches your query:")
        for a in msg["authors"]:
            with st.expander(f"{a['name']}  ·  {len(a['papers'])} matching paper(s)"):
                for p in a["papers"]:
                    url = arxiv_url(p.get("arxiv_id"))
                    title = f"[{p['title']}]({url})" if url else p["title"]
                    st.markdown(f"- {title}  ({p['score'] * 100:.0f}% match)")
    if msg.get("route"):
        st.caption(msg["route"])


st.session_state.setdefault("messages", [])

for n, message in enumerate(st.session_state["messages"]):
    with st.chat_message(message["role"]):
        render(message, n)

if query := st.chat_input("Ask about papers, a research question, or researchers..."):
    st.session_state["messages"].append({"role": "user", "kind": "text", "text": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        intent, conf = resources.intent_classifier().classify(query)
        route = f"Routed as **{intent}** (confidence {conf:.2f})"
        n = len(st.session_state["messages"])

        if intent == PAPERS:
            with st.spinner("Searching papers and summarizing...", show_time=True):
                papers = resources.searcher().search(query, k=5)
                papers = summarize_papers(papers, resources.summarizer(), resources.store())
            reply = {"kind": "papers", "papers": papers}
            render(reply | {"route": route}, n)

        elif intent == QUESTION:
            with st.spinner("Reading relevant papers...", show_time=True):
                stream, papers = answer_question(query, resources.searcher(), resources.summarizer())
            text = st.write_stream(stream)
            reply = {"kind": "answer", "text": text, "papers": papers}
            if papers:
                st.caption("Based on these papers:")
                for i, p in enumerate(papers):
                    render_paper(p, f"{n}-{i}", show_summary=False)
            st.caption(route)

        elif intent == RESEARCHERS:
            with st.spinner("Finding researchers...", show_time=True):
                authors = resources.searcher().find_researchers(query)
            reply = {"kind": "researchers",
                     "authors": [{"name": a.name, "papers": a.papers} for a in authors]}
            render(reply | {"route": route}, n)

        else:
            reply = {"kind": "text", "text": CLARIFY}
            render(reply | {"route": route}, n)

    st.session_state["messages"].append({"role": "assistant", "route": route, **reply})
