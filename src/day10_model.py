import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load Dataset with absolute path resolution from the 'src' folder
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "../data/train.csv")
df = pd.read_csv(data_path)

# 2. Select Features (X) and Target (y)
features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "GarageArea",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt"
]

X = df[features]
y = df["SalePrice"]

# 3. Train/Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Initialize & Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict House Prices on Test Data
predictions = model.predict(X_test)

# 6. Compare Actual vs Predicted (First 10)
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

print("=== FIRST 10 PREDICTIONS VS ACTUAL PRICES ===")
print(comparison.head(10))

# 7. Calculate Regression Metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\n=== MODEL EVALUATION METRICS ===")
print(f"MAE:    ${mae:,.2f}")
print(f"MSE:    {mse:,.2f}")
print(f"RMSE:   ${rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")