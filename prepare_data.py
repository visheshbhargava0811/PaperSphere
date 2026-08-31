"""Build the PaperSphere data artifacts from the raw arXiv metadata snapshot.

Produces:
    data/research_papers.csv              (title, abstract, authors)
    data/research_papers_eda_dataset.csv  (+ categories, definition, journal-ref, update_date)
    data/tfidf_vectorizer.pkl             (fitted TfidfVectorizer)
    data/tfidf_matrix.pkl                 (TF-IDF matrix over the abstracts)

Usage:
    # 1. Download the dataset from Kaggle (see README), unzip it, then:
    uv run python prepare_data.py --input arxiv-metadata-oai-snapshot.json --sample 50000

The raw file is ~4 GB / ~1.7M lines (one JSON object per line), so it is read
as a stream and randomly sub-sampled instead of loaded all at once.
"""

import argparse
import json
import os
import pickle
import random

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from recommendation_engine import preprocess_text

# Primary arXiv category code -> human-readable name used by the Trends page.
CATEGORY_DEFINITIONS = {
    "cs.AI": "Artificial Intelligence", "cs.CL": "Computation and Language",
    "cs.CV": "Computer Vision and Pattern Recognition", "cs.LG": "Machine Learning",
    "cs.NE": "Neural and Evolutionary Computing", "cs.RO": "Robotics",
    "cs.CR": "Cryptography and Security", "cs.DB": "Databases",
    "cs.DC": "Distributed, Parallel, and Cluster Computing", "cs.DS": "Data Structures and Algorithms",
    "cs.HC": "Human-Computer Interaction", "cs.IR": "Information Retrieval",
    "cs.IT": "Information Theory", "cs.SE": "Software Engineering",
    "cs.SY": "Systems and Control", "cs.NI": "Networking and Internet Architecture",
    "cs.CY": "Computers and Society", "cs.GT": "Computer Science and Game Theory",
    "stat.ML": "Machine Learning (Statistics)", "stat.ME": "Methodology",
    "stat.AP": "Applications", "stat.TH": "Statistics Theory", "stat.CO": "Computation",
    "math.OC": "Optimization and Control", "math.PR": "Probability",
    "math.ST": "Statistics Theory", "math.NA": "Numerical Analysis",
    "math.CO": "Combinatorics", "math.AP": "Analysis of PDEs",
    "physics.comp-ph": "Computational Physics", "physics.data-an": "Data Analysis, Statistics and Probability",
    "cond-mat.stat-mech": "Statistical Mechanics", "quant-ph": "Quantum Physics",
    "astro-ph": "Astrophysics", "hep-th": "High Energy Physics - Theory",
    "hep-ph": "High Energy Physics - Phenomenology", "gr-qc": "General Relativity and Quantum Cosmology",
    "q-bio.NC": "Neurons and Cognition", "q-bio.QM": "Quantitative Methods",
    "q-fin.ST": "Statistical Finance", "q-fin.TR": "Trading and Market Microstructure",
    "q-fin.PM": "Portfolio Management", "q-fin.CP": "Computational Finance",
    "econ.EM": "Econometrics", "econ.TH": "Theoretical Economics", "eess.SP": "Signal Processing",
}


def stream_sample(path: str, sample_size: int, seed: int = 42) -> list[dict]:
    """Reservoir-sample `sample_size` records from a JSON-lines file in one pass."""
    rng = random.Random(seed)
    reservoir: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if len(reservoir) < sample_size:
                reservoir.append(rec)
            else:
                j = rng.randint(0, i)
                if j < sample_size:
                    reservoir[j] = rec
    return reservoir


def main() -> None:
    ap = argparse.ArgumentParser(description="Build PaperSphere data artifacts.")
    ap.add_argument("--input", required=True, help="Path to arxiv-metadata-oai-snapshot.json")
    ap.add_argument("--sample", type=int, default=50000, help="Number of papers to sample")
    ap.add_argument("--out-dir", default="data", help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Sampling {args.sample:,} papers from {args.input} ...")
    records = stream_sample(args.input, args.sample)
    df = pd.DataFrame(records)

    # Drop rows with no abstract or title (needed for search + summaries).
    df = df.dropna(subset=["title", "abstract"]).reset_index(drop=True)
    df["title"] = df["title"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["abstract"] = df["abstract"].str.replace(r"\s+", " ", regex=True).str.strip()
    print(f"Kept {len(df):,} papers with title + abstract.")

    # --- 1. research_papers.csv (used by the recommender) ---
    papers = df[["title", "abstract", "authors"]].copy()
    papers_path = os.path.join(args.out_dir, "research_papers.csv")
    papers.to_csv(papers_path, index=False)
    print(f"Wrote {papers_path}")

    # --- 2. research_papers_eda_dataset.csv (used by the Trends page) ---
    eda = df.copy()
    eda["journal-ref"] = eda.get("journal-ref").fillna("Unavailable")
    eda["primary_category"] = eda["categories"].str.split().str[0]
    eda["definition"] = eda["primary_category"].map(CATEGORY_DEFINITIONS).fillna(
        eda["primary_category"]
    )
    eda_cols = ["title", "categories", "primary_category", "definition",
                "journal-ref", "update_date"]
    eda_path = os.path.join(args.out_dir, "research_papers_eda_dataset.csv")
    eda[eda_cols].to_csv(eda_path, index=False)
    print(f"Wrote {eda_path}")

    # --- 3 + 4. TF-IDF vectorizer + matrix ---
    print("Preprocessing abstracts and fitting TF-IDF (this can take a few minutes)...")
    corpus = papers["abstract"].map(preprocess_text)
    vectorizer = TfidfVectorizer(max_features=20000)
    matrix = vectorizer.fit_transform(corpus)

    with open(os.path.join(args.out_dir, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(args.out_dir, "tfidf_matrix.pkl"), "wb") as f:
        pickle.dump(matrix, f)
    print(f"Wrote tfidf_vectorizer.pkl and tfidf_matrix.pkl  (matrix shape {matrix.shape})")

    print("\nDone. All data artifacts are in ./%s" % args.out_dir)


if __name__ == "__main__":
    main()
