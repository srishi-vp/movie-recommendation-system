# Movie Recommendation System (Content-Based Filtering)

A beginner-friendly movie recommender built with Python, Pandas, scikit-learn and Streamlit.
Select a movie and get five similar movies based on genres, keywords and descriptions.

## How it works
1. Load `movies.csv` with Pandas.
2. Remove duplicate titles and fill missing text with empty strings.
3. Combine genres, keywords and overview into one text column.
4. Convert the text to numbers with **TF-IDF**.
5. Compute **cosine similarity** between every pair of movies.
6. `recommend(title)` returns the 5 movies with the highest similarity scores.
7. `app.py` shows the results in a Streamlit dashboard.

Similarity scores range from 0 to 1 (higher = more similar). They are **not accuracy**.

## Dataset
`movies.csv` is a **small hand-written sample of 116 movies** (title, genres, keywords, overview).
The overviews are short summaries written for this project. It is **not** the TMDB 5000 dataset
and is not real scraped data. To use TMDB instead, download `tmdb_5000_movies.csv` from Kaggle,
and map its columns (`title`, `genres`, `keywords`, `overview`) to the same names
(TMDB stores genres/keywords as JSON and needs extra parsing).

## Installation and run
Requires Python 3.9+.

```bash
git clone https://github.com/srishi-vp/movie-recommendation-system.git
cd movie-recommendation-system
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens at http://localhost:8501. Pick a movie, then click **Recommend**.

## Files
- `app.py` – Streamlit dashboard
- `recommender.py` – data loading, TF-IDF, cosine similarity, recommend function
- `movies.csv` – sample dataset
- `requirements.txt` – dependencies
- `references.md` – IEEE references
