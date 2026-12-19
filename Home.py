import streamlit as st

from papersphere import resources
from papersphere.ui import page_setup

page_setup()

st.title("PaperSphere Says Hi!")
col1, col2 = st.columns([0.6, 0.4])
with col1:
    st.image("images/papersphere-logo-main.png")
    st.page_link("pages/Explore.py", label="Explore your interests", icon=":material/explore:",
                 use_container_width=True)
with col2:
    st.write("\n" * 3)
    st.markdown(
        "**PaperSphere** helps you explore research across the full arXiv corpus. "
        "Search semantically for papers, ask the research chatbot a question, find "
        "researchers working on a topic, or get the key insights of any paper. "
        "All you have to do is ask!"
    )
    st.page_link("pages/Summarize.py", label="Summarize a paper", icon=":material/summarize:",
                 use_container_width=True)
    st.page_link("pages/Trends.py", label="What is Trending", icon=":material/chart_data:",
                 use_container_width=True)

if not resources.missing_artifacts():
    st.caption(f"{resources.store().count():,} arXiv papers indexed for semantic search.")
