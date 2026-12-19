"""arXiv category codes -> readable names, and top-level research fields."""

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

# Trends dropdown: field name -> category-code prefixes belonging to it.
FIELDS = {
    "Computer Science": ("cs.",),
    "Economics": ("econ.",),
    "Electrical Engineering": ("eess.",),
    "Mathematics": ("math.",),
    "Physics": ("physics.", "astro-ph", "cond-mat", "gr-qc", "hep-", "math-ph",
                "nlin.", "nucl-", "quant-ph"),
    "Quantitative Biology": ("q-bio.",),
    "Quantitative Finance": ("q-fin.",),
    "Statistics": ("stat.",),
}


def field_of(category: str) -> str | None:
    for field, prefixes in FIELDS.items():
        if category.startswith(prefixes):
            return field
    return None
