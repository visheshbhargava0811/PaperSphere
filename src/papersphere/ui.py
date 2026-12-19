"""Shared Streamlit layout pieces."""

import streamlit as st

from papersphere import resources


def page_setup() -> None:
    st.set_page_config(initial_sidebar_state="collapsed")
    st.logo(image="images/papersphere-logo-sidebar.png",
            icon_image="images/papersphere-logo-main.png", size="large")
    with st.sidebar:
        st.title("Welcome Vishesh! :material/waving_hand:")
        st.write("\n")
        st.page_link("Home.py", label="Home", icon=":material/home:")
        st.page_link("pages/Explore.py", label="Explore", icon=":material/travel_explore:")
        st.page_link("pages/Summarize.py", label="Summarize a paper", icon=":material/summarize:")
        st.page_link("pages/Trends.py", label="Trends", icon=":material/chart_data:")
        st.divider()
        st.page_link("pages/User.py", label="Your Account", icon=":material/person:")


def require_index() -> None:
    """Stop the page with setup instructions if the data artifacts are missing."""
    missing = resources.missing_artifacts()
    if missing:
        st.error("PaperSphere's search index isn't built yet. Missing: " + ", ".join(missing))
        st.code("uv run python prepare_data.py --input <path>/arxiv-metadata-oai-snapshot.json\n"
                "uv run python build_index.py", language="bash")
        st.stop()


def arxiv_url(arxiv_id: str | None) -> str | None:
    return f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None


def authors_line(authors: list[str], limit: int = 4) -> str:
    if len(authors) <= limit:
        return ", ".join(authors)
    return ", ".join(authors[:limit]) + f" + {len(authors) - limit} more"
