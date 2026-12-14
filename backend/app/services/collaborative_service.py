
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from database.connection import get_connection


class CollaborativeFilteringService:

    def __init__(self):
        self.ratings_matrix = None
        self.movie_similarity = None
        self.load_model()

    def load_model(self):

        conn = get_connection()

        ratings = pd.read_sql_query(
            """
            SELECT user_id, movie_id, rating
            FROM ratings
            """,
            conn
        )

        conn.close()

        # Rows = users, columns = movies
        self.ratings_matrix = ratings.pivot(
            index="user_id",
            columns="movie_id",
            values="rating"
        )

        # Fill missing ratings with 0
        filled_matrix = self.ratings_matrix.fillna(0)

        # Calculate similarity between movies
        similarity = cosine_similarity(filled_matrix.T)

        self.movie_similarity = pd.DataFrame(
            similarity,
            index=self.ratings_matrix.columns,
            columns=self.ratings_matrix.columns
        )

        print("Collaborative filtering model loaded!")
        print("User-movie matrix shape:", self.ratings_matrix.shape)
        print("Movie similarity matrix shape:", self.movie_similarity.shape)

    def recommend_for_user(self, user_id, top_n=10):

        if user_id not in self.ratings_matrix.index:
            return []

        user_ratings = self.ratings_matrix.loc[user_id]

        # Movies the user has already rated
        rated_movies = user_ratings.dropna()

        # Only use positively rated movies
        liked_movies = rated_movies[rated_movies >= 4.0]

        if liked_movies.empty:
            return []

        scores = {}

        # Find movies similar to movies the user likes
        for movie_id, rating in liked_movies.items():

            similar_movies = self.movie_similarity[movie_id]

            weight = rating / 5.0

            for candidate_id, similarity in similar_movies.items():

                # Don't recommend movies already rated
                if candidate_id in rated_movies.index:
                    continue

                if similarity <= 0:
                    continue

                scores[candidate_id] = (
                    scores.get(candidate_id, 0)
                    + similarity * weight
                )

        # Sort recommendations by score
        ranked_movies = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]

        if not ranked_movies:
            return []

        movie_ids = [movie_id for movie_id, score in ranked_movies]

        conn = get_connection()

        placeholders = ",".join("?" for _ in movie_ids)

        movies = pd.read_sql_query(
            f"""
            SELECT movie_id, title, year, genres
            FROM movies
            WHERE movie_id IN ({placeholders})
            """,
            conn,
            params=movie_ids
        )

        conn.close()

        movie_lookup = movies.set_index("movie_id").to_dict("index")

        recommendations = []

        for movie_id, score in ranked_movies:

            if movie_id in movie_lookup:

                recommendations.append({
                    "movie_id": int(movie_id),
                    "title": movie_lookup[movie_id]["title"],
                    "year": movie_lookup[movie_id]["year"],
                    "genres": movie_lookup[movie_id]["genres"],
                    "similarity_score": float(score)
                })

        return recommendations


collaborative_service = CollaborativeFilteringService()
