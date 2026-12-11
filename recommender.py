"""Content-based movie recommender using TF-IDF and cosine similarity."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_data(path="movies.csv"):
    """Step 1 and 2: load the CSV, then clean missing values and duplicates."""
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset="title")            # remove duplicate movies
    df = df.dropna(subset=["title"])                   # a movie needs a title
    df[["genres", "keywords", "overview"]] = df[["genres", "keywords", "overview"]].fillna("")
    return df.reset_index(drop=True)


def build_model(df):
    """Step 3, 4 and 5: combine text, apply TF-IDF, compute cosine similarity."""
    # Genres are repeated so they count a little more than the other text.
    df["combined"] = (df["genres"] + " ") * 2 + df["keywords"] + " " + df["overview"]
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["combined"])
    similarity = cosine_similarity(tfidf_matrix)
    return tfidf_matrix, similarity


def recommend(title, df, similarity, n=5):
    """Step 6: return the n movies most similar to the given title."""
    if title not in df["title"].values:
        raise ValueError(f"Movie '{title}' not found in the dataset.")
    idx = df.index[df["title"] == title][0]
    scores = sorted(enumerate(similarity[idx]), key=lambda x: x[1], reverse=True)
    top = [s for s in scores if s[0] != idx][:n]       # skip the movie itself
    result = df.iloc[[i for i, _ in top]][["title", "genres", "overview"]].copy()
    result["similarity_score"] = [round(float(s), 3) for _, s in top]
    return result.reset_index(drop=True)
