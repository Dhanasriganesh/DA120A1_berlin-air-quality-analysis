import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "data/processed/berlin_ml_dataset.csv")

features = [
    "PM10_Average", "Temperature", "Humidity", "Precipitation",
    "Wind_Speed", "PM10_Lag1", "PM10_Lag2", "PM10_Lag3",
    "Month", "DayOfWeek", "Season"
]

split = int(len(df) * 0.8)
test_df = df.iloc[split:].copy()

X_test = test_df[features]
y_test = test_df["Target_PM10"]

model = joblib.load(BASE_DIR / "models/best_pm10_model.pkl")
predictions = model.predict(X_test)

results = pd.DataFrame({
    "Date": pd.to_datetime(test_df["Date"]) + pd.Timedelta(days=1),
    "Actual_PM10": y_test,
    "Predicted_PM10": predictions
})

REPORT_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

results.to_csv(REPORT_DIR / "predictions.csv", index=False)

plt.figure(figsize=(14, 6))
plt.plot(results["Date"], results["Actual_PM10"], label="Actual PM10")
plt.plot(results["Date"], results["Predicted_PM10"], label="Predicted PM10")
plt.title("Actual vs Predicted Next-Day PM10 Levels in Berlin")
plt.xlabel("Date")
plt.ylabel("PM10 (µg/m³)")
plt.legend()
plt.tight_layout()

plt.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=300)
plt.close()

print("Prediction evaluation completed!")
print("MAE:", round(mean_absolute_error(y_test, predictions), 3))
print("RMSE:", round(mean_squared_error(y_test, predictions) ** 0.5, 3))
print("R2:", round(r2_score(y_test, predictions), 3))
print("Saved predictions to reports/predictions.csv")
print("Saved chart to reports/figures/actual_vs_predicted.png")
