import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from flask import Flask, request, jsonify

# =========================
# 1. LOAD DATA
# =========================

MOVIES_PATH = "movies.csv"
RATINGS_PATH = "ratings.csv"
TAGS_PATH = "tags.csv"

movies = pd.read_csv(MOVIES_PATH)
ratings = pd.read_csv(RATINGS_PATH)
tags = pd.read_csv(TAGS_PATH)

# =========================
# 2. BASIC EDA / CLEANING
# (no plots, only basic checks)
# =========================

# Drop duplicates if any
movies = movies.drop_duplicates(subset=["movieId"])
tags = tags.drop_duplicates(subset=["userId", "movieId", "tag"])

# Fill NaNs in tag
tags["tag"] = tags["tag"].fillna("")

# Simple rating summary per movie (can be useful later)
rating_stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"]).reset_index()
rating_stats.rename(columns={"mean": "avg_rating", "count": "num_ratings"}, inplace=True)

# Merge rating stats into movies
movies = movies.merge(rating_stats, on="movieId", how="left")

# =========================
# 3. METADATA PREP
# =========================

# Aggregate tags per movie into a single string
tags_agg = tags.groupby("movieId")["tag"].apply(lambda x: " ".join(x)).reset_index()
tags_agg.rename(columns={"tag": "all_tags"}, inplace=True)

# Merge tags into movies
movies = movies.merge(tags_agg, on="movieId", how="left")

# Replace NaNs in all_tags with empty string
movies["all_tags"] = movies["all_tags"].fillna("")

# Clean genres: MovieLens genres are pipe-separated, like "Adventure|Animation|Children"
def clean_genres(genres_str):
    if pd.isna(genres_str):
        return ""
    return " ".join(genres_str.replace("-", "").replace("|", " ").split())

movies["clean_genres"] = movies["genres"].apply(clean_genres)

# Build a "metadata soup" for each movie
def build_soup(row):
    title_part = row["title"] if isinstance(row["title"], str) else ""
    genres_part = row["clean_genres"]
    tags_part = row["all_tags"]
    return f"{title_part} {genres_part} {tags_part}"

movies["soup"] = movies.apply(build_soup, axis=1)

# Keep a clean dataframe for later lookup
metadata = movies[["movieId", "title", "soup", "avg_rating", "num_ratings"]].copy()

# Reset index and keep an index lookup
metadata = metadata.reset_index(drop=True)
indices = pd.Series(metadata.index, index=metadata["title"].str.lower()).drop_duplicates()

# =========================
# 4. TF-IDF + COSINE SIMILARITY
# =========================

tfidf = TfidfVectorizer(
    stop_words="english",
    lowercase=True,
    max_features=5000  # to keep it light
)

tfidf_matrix = tfidf.fit_transform(metadata["soup"])

# Cosine similarity matrix
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# =========================
# 5. RECOMMENDER FUNCTION
# =========================

def get_recommendations(
    title,
    cosine_sim_matrix=cosine_sim,
    metadata_df=metadata,
    indices_map=indices,
    top_n=10,
    min_num_ratings=10
):
    """
    Recommend similar movies to the given title using content-based filtering.
    """
    title_lower = title.lower()
    if title_lower not in indices_map:
        raise ValueError(f"Title '{title}' not found in the dataset.")

    idx = indices_map[title_lower]

    # Get similarity scores for this movie with all others
    sim_scores = list(enumerate(cosine_sim_matrix[idx]))

    # Sort by similarity (descending)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Skip index 0 if it is the same movie itself, then select top_n
    sim_scores = sim_scores[1 : top_n + 1]

    movie_indices = [i[0] for i in sim_scores]
    sims = [i[1] for i in sim_scores]

    recs = metadata_df.iloc[movie_indices].copy()
    recs["similarity"] = sims

    # Optional: filter by min_num_ratings to avoid very obscure movies
    if min_num_ratings is not None:
        recs = recs[recs["num_ratings"].fillna(0) >= min_num_ratings]

    # Sort by similarity and then by avg_rating
    recs = recs.sort_values(by=["similarity", "avg_rating"], ascending=[False, False])

    return recs[["movieId", "title", "avg_rating", "num_ratings", "similarity"]]


# =========================
# 6. SAMPLE QUERIES (QUALITATIVE EVAL)
# Run this block directly for quick checks
# =========================

if __name__ == "__main__":
    sample_titles = [
        "Toy Story (1995)",
        "Jumanji (1995)",
        "Pulp Fiction (1994)",
        "Shawshank Redemption, The (1994)"
    ]

    for t in sample_titles:
        print("=" * 80)
        print(f"Recommendations for: {t}")
        try:
            recs = get_recommendations(t, top_n=10, min_num_ratings=20)
            print(recs.to_string(index=False))
        except ValueError as e:
            print(e)

# =========================
# 7. OPTIONAL: SIMPLE FLASK API
# Run:  FLASK_APP=this_script.py flask run
# Then call: /recommend?title=Toy+Story+(1995)&n=5
# =========================

app = Flask(__name__)

@app.route("/recommend", methods=["GET"])
def recommend_endpoint():
    title = request.args.get("title", None)
    n = request.args.get("n", default=10, type=int)
    min_ratings = request.args.get("min_ratings", default=10, type=int)

    if not title:
        return jsonify({"error": "Please provide a 'title' query parameter."}), 400

    try:
        recs = get_recommendations(
            title,
            cosine_sim_matrix=cosine_sim,
            metadata_df=metadata,
            indices_map=indices,
            top_n=n,
            min_num_ratings=min_ratings
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 404

    result = recs.to_dict(orient="records")
    return jsonify({
        "query_title": title,
        "num_results": len(result),
        "results": result
    })


# If you want to run only the Flask app and skip the CLI evaluation,
# comment out the __main__ block above, and run:
#   python this_script.py
#   flask run  (with FLASK_APP env var set)
