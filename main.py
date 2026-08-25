import code.load_data as load_data
import code.preprocessing as preprocessing
import numpy as np
import pandas as pd

ratings = load_data.load_ratings()
movies = load_data.load_movies()


preprocessing.get_similarity()