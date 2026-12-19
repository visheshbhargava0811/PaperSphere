"""Summarization tool: full-paper summary (BART map-reduce) + key insights (LLM)."""

import streamlit as st

from papersphere import resources
from papersphere.insights import SECTIONS, extract_insights
from papersphere.paper_fetch import (download_arxiv_pdf, extract_pdf_text, parse_arxiv_id,
                                     strip_version)
from papersphere.summarizer import map_reduce_summarize
from papersphere.ui import arxiv_url, page_setup

page_setup()
st.header("Summarize a paper")
st.write("Paste an arXiv link or ID, or upload a PDF. BART condenses the full text, "
         "then an LLM extracts the key insights.")

target = st.session_state.pop("summarize_target", "")
ref = st.text_input("arXiv link or ID", value=target, placeholder="e.g. 1706.03762 or https://arxiv.org/abs/1706.03762")
upload = st.file_uploader("...or upload a PDF", type=["pdf"])
go = st.button("Summarize", type="primary", disabled=not (ref or upload)) or bool(target)

if go:
    title, link = "", None
    with st.status("Working on it...", expanded=True) as status:
        try:
            if upload is not None:
                st.write("Reading the uploaded PDF...")
                pdf = upload.getvalue()
                title = upload.name.removesuffix(".pdf")
            else:
                arxiv_id = parse_arxiv_id(ref)
                if not arxiv_id:
                    status.update(label="That doesn't look like an arXiv link or ID.", state="error")
                    st.stop()
                if not resources.missing_artifacts():
                    known = resources.store().get_by_arxiv_id(strip_version(arxiv_id))
                    title = known["title"] if known else ""
                link = arxiv_url(arxiv_id)
                st.write(f"Downloading arXiv:{arxiv_id}...")
                pdf = download_arxiv_pdf(arxiv_id)
                title = title or f"arXiv:{arxiv_id}"

            text = extract_pdf_text(pdf)
            if len(text) < 500:
                status.update(label="Couldn't extract text from this PDF (it may be scanned images).",
                              state="error")
                st.stop()

            summarizer = resources.summarizer()
            st.write(f"Summarizing {len(text.split()):,} words with BART (map-reduce)...")
            summary, chunk_summaries = map_reduce_summarize(text, summarizer)

            insights, llm_error = None, None
            st.write("Extracting key insights with the LLM...")
            try:
                insights = extract_insights(resources.llm(), title, chunk_summaries)
            except Exception as e:  # LLM is optional: still show the BART summary
                llm_error = e
            status.update(label="Done", state="complete", expanded=False)
        except Exception as e:
            status.update(label=f"Failed: {e}", state="error")
            st.stop()

    st.subheader(title)
    if link:
        st.link_button("Open on arXiv", link)
    st.markdown("#### Summary")
    st.markdown(summary)

    if insights:
        st.markdown("#### Key insights")
        cols = st.columns(2)
        for i, name in enumerate(SECTIONS):
            with cols[i % 2].container(border=True):
                st.markdown(f"**{name}**")
                st.markdown(insights.get(name) or "_Not stated._")
    else:
        st.warning(f"Key-insight extraction is unavailable ({llm_error}). "
                   "Check the LLM settings in the README.")

    with st.expander(f"Section-by-section summaries ({len(chunk_summaries)})"):
        for i, s in enumerate(chunk_summaries, 1):
            st.markdown(f"**{i}.** {s}")

    md = f"# {title}\n\n## Summary\n{summary}\n\n"
    if insights:
        md += "\n".join(f"## {k}\n{v}\n" for k, v in insights.items())
    st.download_button("Download as Markdown", md, file_name="papersphere-summary.md")
