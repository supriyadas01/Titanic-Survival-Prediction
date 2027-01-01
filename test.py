import pandas as pd
import numpy as np
import sklearn

df = pd.read_csv("data/titanic.csv")

print("Setup successful!")
print("Dataset shape:", df.shape)
print(df.head())