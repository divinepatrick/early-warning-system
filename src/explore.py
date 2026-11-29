import pandas as pd
from config import DATA_FILE, PASS_MARK

df = pd.read_csv(DATA_FILE, sep=";")
print(df.shape)
print(df.head())
print("Missing values:", df.isna().sum().sum())

df["at_risk"] = (df["G3"] < PASS_MARK).astype(int)
print(df["at_risk"].value_counts(normalize=True))