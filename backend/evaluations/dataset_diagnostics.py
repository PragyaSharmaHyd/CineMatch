import pandas as pd
from database.connection import get_connection

conn = get_connection()

ratings = pd.read_sql_query(
    "SELECT user_id, movie_id, rating FROM ratings",
    conn
)

movies = pd.read_sql_query(
    "SELECT movie_id, title, genres FROM movies",
    conn
)

tags = pd.read_sql_query(
    "SELECT movie_id, tag FROM tags",
    conn
)

conn.close()

print("\n===== DATASET DIAGNOSTICS =====")

print("\nRatings:")
print("Total ratings:", len(ratings))
print("Unique users:", ratings["user_id"].nunique())
print("Unique rated movies:", ratings["movie_id"].nunique())

print("\nUser rating distribution:")
print(ratings.groupby("user_id").size().describe())

print("\nMovie rating distribution:")
print(ratings.groupby("movie_id").size().describe())

print("\nTags:")
print("Total tags:", len(tags))
print("Movies with tags:", tags["movie_id"].nunique())

print("\nMovies without tags:")
print(len(movies) - tags["movie_id"].nunique())

print("\nRating distribution:")
print(ratings["rating"].value_counts().sort_index())

print("\n==============================")