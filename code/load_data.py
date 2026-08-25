import pandas as pd
from pathlib import Path


def read_csv_file(path):
    dataFile = pd.read_csv(path)

    return dataFile

def load_ratings():
    ratings = read_csv_file(DATA_DIR / "ml-latest-small/ratings.csv")

    return ratings

def load_movies():
    movies = read_csv_file(DATA_DIR / "ml-latest-small/movies.csv")

    return movies

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"