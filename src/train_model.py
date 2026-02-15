# Housing Price Regression Project
# Using custom dataset
# Author: MK

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------
# 1. Load Dataset
# -----------------------------
print("Loading dataset...")
data = pd.read_csv("../data/real_estate_dataset.csv")

print("\nDataset shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())


# -----------------------------
# 2. Feature Selection
# -----------------------------
# Drop ID column (not useful for prediction)
data = data.drop(columns=["ID"])

X = data.drop("Price", axis=1)
y = data["Price"]


# -----------------------------
# 3. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -----------------------------
# 4. Models to Compare
# -----------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=200, random_state=42
    ),
    "Gradient Boosting Regressor": GradientBoostingRegressor(
        random_state=42
    )
}


# -----------------------------
# 5. Training & Evaluation
# -----------------------------
results = []

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })


# -----------------------------
# 6. Results Comparison
# -----------------------------
results_df = pd.DataFrame(results)

print("\n==============================")
print(" MODEL PERFORMANCE COMPARISON ")
print("==============================")
print(results_df.sort_values(by="R2 Score", ascending=False))


# -----------------------------
# 7. Best Model
# -----------------------------
best_model = results_df.sort_values(
    by="R2 Score", ascending=False
).iloc[0]

print("\nBest Performing Model:")
print(best_model)
