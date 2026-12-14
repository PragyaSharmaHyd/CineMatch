
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

from database.connection import get_connection


def evaluate_model(k=10):

    conn = get_connection()

    ratings_df = pd.read_sql_query(
        "SELECT user_id, movie_id, rating FROM ratings",
        conn
    )

    conn.close()

    train_parts = []
    test_parts = []

    # Split ratings separately for each user
    for user_id, user_ratings in ratings_df.groupby("user_id"):

        if len(user_ratings) < 5:
            continue

        train, test = train_test_split(
            user_ratings,
            test_size=0.2,
            random_state=42
        )

        train_parts.append(train)
        test_parts.append(test)

    train_df = pd.concat(train_parts)
    test_df = pd.concat(test_parts)

    print("Training data:", len(train_df))
    print("Testing data:", len(test_df))

    # Build user-movie matrix ONCE
    ratings_matrix = train_df.pivot(
        index="user_id",
        columns="movie_id",
        values="rating"
    )

    # Calculate movie similarities ONCE
    print("Calculating movie similarities...")

    similarity = cosine_similarity(
        ratings_matrix.fillna(0).T
    )

    movie_similarity = pd.DataFrame(
        similarity,
        index=ratings_matrix.columns,
        columns=ratings_matrix.columns
    )

    print("Similarity calculation complete!")

    # Evaluate users
    precision_scores = []
    recall_scores = []

    total_hits = 0
    total_recommendations = 0
    total_relevant_movies = 0
    users_evaluated = 0

    for user_id, user_test in test_df.groupby("user_id"):

        if user_id not in ratings_matrix.index:
            continue

        user_train = ratings_matrix.loc[user_id].dropna()

        relevant_movies = set(
            user_test[user_test["rating"] >= 4.0]["movie_id"]
        )

        if not relevant_movies:
            continue

        liked_movies = user_train[user_train >= 4.0]

        scores = {}

        for movie_id, rating in liked_movies.items():

            if movie_id not in movie_similarity.columns:
                continue

            similar_movies = movie_similarity[movie_id]

            for candidate_id, sim in similar_movies.items():

                if candidate_id in user_train.index:
                    continue

                if sim <= 0:
                    continue

                scores[candidate_id] = (
                    scores.get(candidate_id, 0)
                    + sim * (rating / 5.0)
                )

        ranked = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:k]

        recommended_ids = [movie_id for movie_id, _ in ranked]

        hits = len(set(recommended_ids) & relevant_movies)

        precision_scores.append(hits / k)
        recall_scores.append(hits / len(relevant_movies))

        total_hits += hits
        total_recommendations += len(recommended_ids)
        total_relevant_movies += len(relevant_movies)

        users_evaluated += 1

    print("\nCineMatch Collaborative Filtering Evaluation")
    print("Users evaluated:", users_evaluated)
    print(f"Precision@{k}: {sum(precision_scores) / len(precision_scores):.4f}")
    print(f"Recall@{k}: {sum(recall_scores) / len(recall_scores):.4f}")
    print("Total recommendations:", total_recommendations)
    print("Total relevant test movies:", total_relevant_movies)
    print("Total hits:", total_hits)


if __name__ == "__main__":
    evaluate_model(k=10)
