import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Automatically locate the data folder from inside 'src'
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "../data/train.csv")

# Load dataset
df = pd.read_csv(data_path)

print("--- DATASET INFO ---")
print(df.info())

print("\n--- SUMMARY STATISTICS ---")
print(df.describe())

# Generate and save correlation matrix screenshot
plt.figure(figsize=(10, 8))
numeric_df = df.select_dtypes(include=["number"])
correlation_matrix = numeric_df.corr()
sns.heatmap(
    correlation_matrix[["SalePrice"]].sort_values(by="SalePrice", ascending=False).head(10),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Top Features Correlated with Sale Price")

# Save to screenshots folder
screenshot_path = os.path.join(current_dir, "../screenshots/correlation_matrix.png")
plt.savefig(screenshot_path, bbox_inches="tight")
plt.show()

print("Correlation matrix plot saved successfully to screenshots folder!")