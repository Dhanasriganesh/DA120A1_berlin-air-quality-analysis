import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "data/processed/berlin_ml_dataset.csv")

features = [
    "PM10_Average", "Temperature", "Humidity", "Precipitation",
    "Wind_Speed", "PM10_Lag1", "PM10_Lag2", "PM10_Lag3",
    "Month", "DayOfWeek", "Season"
]

X = df[features]
y = df["Target_PM10"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=12,
        min_samples_leaf=2, random_state=42, n_jobs=-1
    )
}

results = []
best_model = None
best_rmse = float("inf")
best_name = ""

for name, model in models.items():
    print(f"\nTraining {name}...", flush=True)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    print(f"MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.3f}")

    if rmse < best_rmse:
        best_rmse = rmse
        best_model = model
        best_name = name

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

pd.DataFrame(results).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
joblib.dump(best_model, MODEL_DIR / "best_pm10_model.pkl")

print("\nModel comparison:")
print(pd.DataFrame(results))
print(f"\nBest model: {best_name}")
print("Model saved successfully.")
