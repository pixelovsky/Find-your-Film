import pandas as pd

def read_csv_file(path):
    dataFile = pd.read_csv(path)

    return dataFile