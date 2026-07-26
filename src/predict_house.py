import os
import pickle

# Automatically find the absolute path of the 'src' folder and locate the model
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, "../models/house_price_model.pkl")

# Define multiple houses to predict at once
# Features: [OverallQual, GrLivArea, GarageCars, GarageArea, YearBuilt, FullBath, TotalBsmtSF]
houses_data = [
    [8, 2200, 2, 550, 2005, 2, 1200],  # House 1
    [6, 1500, 1, 300, 1998, 2, 900],   # House 2
    [9, 3000, 3, 750, 2015, 3, 1800]   # House 3
]

try:
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    
    # Predict prices for all houses
    predictions = model.predict(houses_data)
    
    print("--- BATCH PREDICTIONS ---")
    for i, price in enumerate(predictions, 1):
        print(f"House {i}: ${price:,.2f}")
    print("=========================")

except FileNotFoundError:
    print(f"Model file not found at: {model_path}. Please check your folder structure.")