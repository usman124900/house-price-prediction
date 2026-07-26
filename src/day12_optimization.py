import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load Dataset
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "../data/train.csv")
df = pd.read_csv(data_path)

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "GarageArea",
    "YearBuilt",
    "FullBath",
    "TotalBsmtSF",
]
X = df[features].fillna(0)
y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
residuals = y_test - predictions

# Residual Plot
plt.figure(figsize=(8, 6))
plt.scatter(predictions, residuals, alpha=0.5, color="purple")
plt.axhline(y=0, color="r", linestyle="--", lw=2)
plt.xlabel("Predicted Price")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residual Plot: Diagnosing Model Errors")
plt.grid(True)

# Save to screenshots folder
screenshot_path = os.path.join(current_dir, "../screenshots/residual_plot.png")
plt.savefig(screenshot_path, bbox_inches="tight")
plt.show()

print("residual_plot.png saved successfully to screenshots folder!")