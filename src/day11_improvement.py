import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Load Dataset
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "../data/train.csv")
df = pd.read_csv(data_path)

# Feature Set 2 (Extended - 7 features)
features_v2 = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "GarageArea",
    "YearBuilt",
    "FullBath",
    "TotalBsmtSF",
]

X = df[features_v2].fillna(0)
y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Actual vs Predicted Plot with Ideal Diagonal Line
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.5, color="green")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices (Model Version 2)")
plt.plot(
    [y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2
)
plt.grid(True)

# Save to screenshots folder
screenshot_path = os.path.join(
    current_dir, "../screenshots/actual_vs_predicted.png"
)
plt.savefig(screenshot_path, bbox_inches="tight")
plt.show()

print("actual_vs_predicted.png saved successfully to screenshots folder!")