import pandas as pd
import plotly.express as px
import streamlit as st

from papersphere import config
from papersphere.categories import FIELDS, field_of
from papersphere.ui import page_setup

page_setup()
st.header("Emerging Trends")


@st.cache_data(show_spinner="Loading trends data...")
def load_eda() -> pd.DataFrame:
    df = pd.read_parquet(config.EDA_PATH)
    df["field"] = df["primary_category"].map(field_of)
    df["year"] = pd.to_datetime(df["update_date"], errors="coerce").dt.year
    return df


if not config.EDA_PATH.exists():
    st.error(f"Missing {config.EDA_PATH}. Run prepare_data.py first.")
    st.stop()

df = load_eda()
option = st.selectbox("Research Field", list(FIELDS), index=None)

if option:
    sub = df[df["field"] == option]
    st.caption(f"{len(sub):,} papers in {option}")

    top = sub["definition"].value_counts().head(15).rename_axis("sub-field").reset_index(name="count")
    st.subheader("Most researched sub-fields")
    st.plotly_chart(px.pie(top, values="count", names="sub-field"))

    per_year = sub.dropna(subset=["year"]).groupby(["year", "definition"]).size().reset_index(name="count")
    leaders = per_year.loc[per_year.groupby("year")["count"].idxmax()]
    st.subheader("Research landscape: most active sub-field each year")
    st.plotly_chart(px.bar(leaders, x="year", y="count", color="definition",
                           hover_data=["definition", "count"]))

    journals = sub[sub["journal_ref"] != "Unavailable"].copy()
    # journal-ref strings include volume/pages ("Phys. Rev. D 76, 044016 (2007)"); keep the name.
    journals["journal"] = journals["journal_ref"].str.extract(r"^([^\d(,]+)")[0].str.strip(" .,")
    top_j = (journals.dropna(subset=["journal"]).groupby("definition")["journal"]
             .agg(lambda s: s.value_counts().idxmax()).rename("top_journal").reset_index())
    counts = journals.groupby("definition").size().rename("count").reset_index()
    top_j = top_j.merge(counts, on="definition").nlargest(15, "count")
    st.subheader("Most published journal per sub-field")
    fig = px.bar(top_j, x="count", y="definition", hover_data=["top_journal"], orientation="h",
                 color_discrete_sequence=["teal"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig)
