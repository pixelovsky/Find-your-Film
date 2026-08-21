from code.loadData import read_csv_file
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

ratings = read_csv_file(DATA_DIR / "ml-latest-small/ratings.csv")
movies = read_csv_file(DATA_DIR / "ml-latest-small/movies.csv")

def cosine_similarity_a(a, b):
    inner_product_of_vectors = np.dot(a, b)
    norms_product = np.linalg.norm(a) * np.linalg.norm(b)
    result = np.clip(inner_product_of_vectors / norms_product, -1, 1)
    return np.ceil(result * 100) / 100

def cosine_similarity(a):
    matrix = a.values
    inner_product_of_vectors = np.dot(matrix, matrix.T)
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1
    result = inner_product_of_vectors / norms[:, np.newaxis]
    result = np.clip(result / norms, -1 ,1)

    return result

def get_pivot_rating():
    ratings_filtered = ratings[ratings["movieId"].isin(popular_movies)].copy()
    pivot_rating = ratings_filtered.pivot(index="userId", columns="movieId", values="rating")
    return pivot_rating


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

# print(df - mean)

# print(df_centered)

ania = df_centered.loc["Ania"].values
darek = df_centered.loc["Darek"].values
celina = df_centered.loc["Celina"].values
bartek = df_centered.loc["Bartek"].values

# for user in df_centered.index:
#     vector = df_centered.loc[user].values
#     for i in user.id:
#         print(i)
#     # print(user, ":test:" ,vector)

user_score_list = []

for user_a in df_centered.index:
    tmp_user_list = []
    vector_a = df_centered.loc[user_a].values
    for user_b in df_centered.index:
        vector_b = df_centered.loc[user_b].values
        tmp_user_list.append(cosine_similarity_a(vector_a, vector_b))

    user_score_list.append(tmp_user_list)


        # print(f"{user_a}, {cosine_similarity(vector_a, vector_b)}")
        
similarity_matrix = pd.DataFrame(
    user_score_list,
    index=df_centered.index,
    columns=df_centered.index)
list_of_users = []
for users in pivot_rating.index:
    tmp_user = {
        "userID": users,
        "mean": pivot_rating.loc[users].mean()
    }
    list_of_users.append(tmp_user)

user_average_rating = pivot_rating.mean(axis=1)
# print("Answer 1:", user_average_rating)

user_centered = pivot_rating.sub(user_average_rating, axis=0)

# print("Test", user_centered.shape) #answer 2

# print("Check result:", user_centered.isna().sum().sum())
user_centered = user_centered.fillna(0)
# print("Check result after:", user_centered.isna().sum().sum())

# print("Verify:", user_centered.sum(axis=1).abs().max())

test = cosine_similarity(user_centered)
zero_position = np.where(np.diag(test) == 0)[0]
print(zero_position)
print(pivot_rating.loc[53].dropna())
print("Symmetry", np.allclose(test, test.T))

similarity_df = pd.DataFrame(test, index=pivot_rating.index, columns=pivot_rating.index)
print(similarity_df.loc[1].sort_values(ascending=False).head(11))

common = (pivot_rating.loc[1].notna() & pivot_rating.loc[301].notna()).sum()
print(common)