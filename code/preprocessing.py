import numpy as np
import pandas as pd
import code.load_data as load_data

def cosine_similarity(vectors_data_frame):
    matrix = vectors_data_frame.values
    inner_product_of_vectors = np.dot(matrix, matrix.T)
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1
    result = inner_product_of_vectors / norms[:, np.newaxis]
    result = np.clip(result / norms, -1 ,1)

    return result

def get_popular_movies(ratings, how_many_movies):
    movie_counts = ratings.groupby("movieId").size()
    mask = movie_counts >= how_many_movies
    popular_movies = movie_counts[mask].index

    return popular_movies

def get_pivot_rating(ratings, popular_movies):
    ratings_filtered = ratings[ratings["movieId"].isin(popular_movies)].copy()
    pivot_rating = ratings_filtered.pivot(index="userId", columns="movieId", values="rating")

    return pivot_rating

def get_user_center(pivot_rating):
    user_average_rating = pivot_rating.mean(axis=1)
    user_centered = pivot_rating.sub(user_average_rating, axis=0)
    user_centered = user_centered.fillna(0)

    return user_centered

# def build_similarity_matrix()

def get_similarity():
    ratings = load_data.load_ratings()
    popular_movies = get_popular_movies(ratings, 10)
    pivot_rating = get_pivot_rating(ratings, popular_movies)
    used_center = get_user_center(pivot_rating)
    cos_sim = cosine_similarity(used_center)
    similarity_df = pd.DataFrame(cos_sim, index=pivot_rating.index, columns=pivot_rating.index)

    print(similarity_df.loc[1].sort_values(ascending=False).head(11))

    common = (pivot_rating.loc[1].notna() & pivot_rating.loc[301].notna()).sum()
    print(common)
