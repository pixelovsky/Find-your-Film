from code.loadData import read_csv_file
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

ratings = read_csv_file(DATA_DIR / "ml-latest-small/ratings.csv")
movies = read_csv_file(DATA_DIR / "ml-latest-small/movies.csv")


# print("Ratings shape:", ratings.shape)
# print("Head:", ratings.head())
# print("Null:", ratings.isnull().sum())
# print("Movies shape:", movies.shape)
# print("Head:", movies.head())
# print("Null:", movies.isnull().sum())

# print("Unique Movies:", movies["movieId"].nunique())
# print("Unique Users", ratings["userId"].nunique())

# print("Rating distribution", ratings["rating"].value_counts().sort_index())

# print("Average number of ratings per user:", ratings.groupby("userId").size().describe())

# print("Average number of ratings per movie:", ratings.groupby('movieId').size().describe())
# print("Average number of ratings per movie:", ratings.groupby('movieId').size())

# thresholds = [1, 5, 10, 20, 50]
# movie_counts = ratings.groupby("movieId").size()

# for t in thresholds:
#     count = (movie_counts >= t).sum()
#     print(f"Threshold {t}: {count} movies")

# step 1
movie_counts = ratings.groupby("movieId").size()
mask = movie_counts >= 10
# print(mask)
# step 2
# print(movie_counts[mask])
# step 3
popular_movies = movie_counts[mask].index
# print(popular_movies)
# step 4
ratings_filtered = ratings[ratings["movieId"].isin(popular_movies)].copy()
pivot_rating = ratings_filtered.pivot(index="userId", columns="movieId", values="rating")

# print("Shape: ", pivot_rating.shape)
# print("Head: ", pivot_rating.head())

# print("Matrix size:", pivot_rating.size)
# print("Filled values: ", pivot_rating.notna().sum().sum())

# print("Percentage filled: ", (pivot_rating.notna().sum().sum()/pivot_rating.size)*100)

df = pd.DataFrame({'Ania': [5, 2, 5],
                   'Darek': [3, 1, 3],
                   'Celina': [2, 5, 1.5],
                   'Bartek': [4.5, 1.5, 4.5]})
df = pd.DataFrame({'Matrix': [5, 3, 2, 4.5],
                   'Titanic': [2, 1, 5, 1.5],
                   'Rambo': [5, 3, 1.5, 4.5]},
                   index=["Ania", "Darek", "Celina", "Bartek"])

mean = df.mean(axis=1)
df_centered = df.sub(mean, axis=0)

print(df - mean)

print(df_centered)