
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

def merge_datasets():
    print("Loading datasets...")

    air = pd.read_csv(
        PROCESSED_DIR / "berlin_pm10_cleaned.csv",
        parse_dates=["Date"]
    )

    weather = pd.read_csv(
        PROCESSED_DIR / "berlin_weather_cleaned.csv",
        parse_dates=["Date"]
    )

    print("Merging air quality and weather data...")

    merged = pd.merge(
        air,
        weather,
        on="Date",
        how="inner"
    )

    stations = ["010 Wedding", "042 Neukölln", "171 Mitte"]
    merged["PM10_Average"] = merged[stations].mean(axis=1)

    merged = merged.sort_values("Date")

    output_file = PROCESSED_DIR / "berlin_air_quality_weather.csv"
    merged.to_csv(output_file, index=False)

    print("\nMerged dataset preview:")
    print(merged.head())

    print("\nDataset shape:", merged.shape)
    print("\nMissing values:")
    print(merged.isnull().sum())

    print("\nSaved to:", output_file)

if __name__ == "__main__":
    merge_datasets()
