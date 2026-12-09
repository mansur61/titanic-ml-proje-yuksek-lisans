from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent


def load_data(filename="train.csv"):
    path = BASE_DIR / "data" / filename
    return pd.read_csv(path)