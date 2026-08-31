import os
import pickle

import nltk
import numpy as np
import pandas as pd
import torch
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

# Paths are overridable via env vars so the app can run on any machine.
DATA_DIR = os.environ.get("PAPERSPHERE_DATA_DIR", "data")
LOCAL_MODEL_PATH = os.environ.get("PAPERSPHERE_MODEL_PATH", "./local_bart_model")


def get_device():
    """Pick the best available torch device (Apple Silicon MPS, CUDA, or CPU).

    Override with PAPERSPHERE_DEVICE=cpu|mps|cuda if needed.
    """
    override = os.environ.get("PAPERSPHERE_DEVICE")
    if override:
        return torch.device(override)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def ensure_nltk_data():
    """Download the NLTK corpora this app needs, if they aren't already present."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def build_summarizer():
    """Create the local BART summarization pipeline on the best available device."""
    device = get_device()
    return pipeline("summarization", model=LOCAL_MODEL_PATH, max_length=100, device=device)


def model_init():
    with open(os.path.join(DATA_DIR, "tfidf_vectorizer.pkl"), "rb") as x:
        tfidf_vectorizer = pickle.load(x)

    return tfidf_vectorizer

def read_data():
    research_papers = pd.read_csv(os.path.join(DATA_DIR, "research_papers.csv"))

    with open(os.path.join(DATA_DIR, "tfidf_matrix.pkl"), "rb") as w:
        paper_vectors = pickle.load(w)

    return research_papers, paper_vectors

# Built once and reused — rebuilding these per call is the main bottleneck when
# preprocessing tens of thousands of abstracts.
_STOPWORDS = None
_LEMMATIZER = None


def _get_preprocessors():
    global _STOPWORDS, _LEMMATIZER
    if _STOPWORDS is None:
        ensure_nltk_data()
        _STOPWORDS = set(stopwords.words("english"))  # set membership is O(1)
        _LEMMATIZER = WordNetLemmatizer()
    return _STOPWORDS, _LEMMATIZER


def preprocess_text(text: str) -> str:
    stop_words, lemmatizer = _get_preprocessors()
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]  # Remove stopwords
    tokens = [lemmatizer.lemmatize(word) for word in tokens]  # Lemmatize

    return " ".join(tokens)

def classify_query_intent(query: str) -> str:
    # Convert query to lowercase
    query = query.lower()
    
    # Define keywords for papers and professors
    paper_keywords = ["paper", "research", "study", "article", "journal", "find", "recommend"]
    professor_keywords = ["professor", "collaborate", "researcher", "faculty", "expert", "mentor"]
    
    # Check if any keywords for papers or professors appear in the query
    if any(keyword in query for keyword in paper_keywords):
        return "papers"
    elif any(keyword in query for keyword in professor_keywords):
        return "professors"
    else:
        return "unknown"

def simplify_query(query: str, summarizer) -> str:
    # Simplify the query using the LLM
    simplified_query = summarizer(query, max_length=35, min_length=5, do_sample=False)[0]['summary_text']
    return simplified_query

def get_query_based_recommendations(query: str, tfidf_matrix, tfidf_vectorizer, research_papers, summarizer, num_rec: int) -> list:
    # Preprocess the query (similar preprocessing as your papers' abstracts)
    query = preprocess_text(query)
    
    # Vectorize the user query
    query_vector = tfidf_vectorizer.transform([query])  # Using the same tfidf_vectorizer for query vectorization
    
    # Calculate cosine similarity between query vector and all paper abstract vectors
    sim = cosine_similarity(query_vector, tfidf_matrix)  # shape (1, n_papers)
    sim = sim.reshape(sim.shape[1])  # Flatten to shape (n_papers,)
    
    # Get the indices of the top n similar papers (highest cosine similarity)
    top_n_idx = np.argsort(-sim)[:num_rec]
    recommended_papers = research_papers.iloc[top_n_idx].copy()

    recommended_papers['Match Score'] = sim[top_n_idx]
    recommended_papers['combined_text'] = recommended_papers['title'] + " " + recommended_papers['abstract']

    # Running summarization
    summaries = [summarizer(paper['combined_text'])[0]['summary_text'] for _, paper in recommended_papers.iterrows()]
    recommended_papers.loc[:, 'Summary'] = summaries

    return recommended_papers[['title','abstract', 'authors', 'Summary', 'Match Score']]

def process_user_query(query: str, tfidf_matrix, tfidf_vectorizer, research_papers, summarizer, num_rec: int):
    intent = classify_query_intent(query)

    if intent == "unknown":
        response = ("It seems like your query is a bit unclear. Could you please specify:\n"
        "1. Are you looking for research papers in a specific topic?\n"
        "2. Are you interested in collaborating with professors or researchers?\n"
        "3. Or, are you seeking something else?\n"
        "Feel free to refine your query, and I can assist you better!")
        return response
        
    elif intent == "papers":
        # If the intent is to find papers, simplify the query and show paper recommendations
        simplified_query = simplify_query(query, summarizer)  # Use the previous simplification logic
        return get_query_based_recommendations(simplified_query, tfidf_matrix, tfidf_vectorizer, research_papers, summarizer, num_rec)
    
    elif intent == "professors":
        # If the intent is to find professors, match the query with professors
        simplified_query = simplify_query(query, summarizer)
        df = get_query_based_recommendations(simplified_query, tfidf_matrix, tfidf_vectorizer, research_papers, summarizer, num_rec)
        return df[['authors']]

if __name__ == "__main__":
    user_input = "quantum computing and machine learning"

    tfidf_vectorizer = model_init()
    research_papers, paper_vectors = read_data()
    summarizer = build_summarizer()
    df = process_user_query(
        user_input, paper_vectors, tfidf_vectorizer, research_papers, summarizer, 5
    )

    print(df)