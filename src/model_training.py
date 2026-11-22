import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "berlin_air_quality_weather.csv"

df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Next-day PM10 target
df["Target_PM10"] = df["PM10_Average"].shift(-1)

# Historical PM10 features
df["PM10_Lag1"] = df["PM10_Average"].shift(1)
df["PM10_Lag2"] = df["PM10_Average"].shift(2)
df["PM10_Lag3"] = df["PM10_Average"].shift(3)

# Calendar features
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.day_of_week

df["Season"] = df["Month"].map({
    12: 4, 1: 4, 2: 4,
    3: 1, 4: 1, 5: 1,
    6: 2, 7: 2, 8: 2,
    9: 3, 10: 3, 11: 3
})

# Keep only required modelling columns
columns = [
    "Date", "PM10_Average", "Temperature", "Humidity",
    "Precipitation", "Wind_Speed", "PM10_Lag1",
    "PM10_Lag2", "PM10_Lag3", "Month",
    "DayOfWeek", "Season", "Target_PM10"
]

df = df[columns].dropna().reset_index(drop=True)

output_file = BASE_DIR / "data" / "processed" / "berlin_ml_dataset.csv"
df.to_csv(output_file, index=False)

print("ML dataset created successfully!")
print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum())
print("\nSaved to:", output_file)