"""Streamlit dashboard for the Movie Recommendation System."""

import streamlit as st
from recommender import load_data, build_model, recommend

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬")


@st.cache_data
def prepare():
    df = load_data("movies.csv")
    _, similarity = build_model(df)
    return df, similarity


df, similarity = prepare()

st.title("🎬 Movie Recommendation System")
st.write(
    "A content-based recommender. It compares movie genres, keywords and "
    "descriptions using TF-IDF and cosine similarity."
)
st.caption(
    "Dataset: small hand-written sample of 116 movies (not the TMDB dataset)."
)

selected = st.selectbox("Select a movie", sorted(df["title"]))

if st.button("Recommend"):
    results = recommend(selected, df, similarity, n=5)
    st.subheader(f"Movies similar to {selected}")
    for i, row in results.iterrows():
        st.markdown(f"**{i + 1}. {row['title']}**")
        st.write(f"Genres: {row['genres']}")
        st.write(row["overview"])
        st.write(f"Similarity score: {row['similarity_score']:.3f} (0 to 1, higher is more similar)")
        st.divider()
