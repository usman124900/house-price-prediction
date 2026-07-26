import os
import pandas as pd

# 1. Load dataset with absolute path resolution from the 'src' folder
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "../data/train.csv")
df = pd.read_csv(data_path)

# Task 2 - Inspect Missing Values (Clean Output)
missing = df.isnull().sum()
missing = missing[missing > 0]
print("=== BEFORE CLEANING ===")
print(missing.sort_values(ascending=False))

# Task 3 - Fill Numerical Values (Using Mean)
df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].mean())

# Task 4 - Fill Categorical Values (Using Mode)
df["GarageType"] = df["GarageType"].fillna(df["GarageType"].mode()[0])

# Task 5 - Drop Very Sparse Columns
columns_to_drop = ["Alley", "PoolQC", "Fence", "MiscFeature"]
df.drop(columns=columns_to_drop, inplace=True)

# Task 6 - Verify Cleaning
print("\n=== AFTER CLEANING ===")
print(df.info())