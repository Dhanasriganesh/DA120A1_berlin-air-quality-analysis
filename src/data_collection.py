
import requests
import pandas as pd
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Berlin official PM10 data source
URL = "https://luftdaten.berlin.de/core/pm10.csv"

params = {
    "start[date]": "01.01.2016",
    "start[hour]": "01",
    "end[date]": "31.12.2025",
    "end[hour]": "23",
    "period": "24h",
    "stationgroup": "background",
    "timespan": "custom"
}


def collect_air_quality_data():

    print("Downloading Berlin PM10 air quality data...")

    try:
        response = requests.get(URL, params=params, timeout=120)
        response.raise_for_status()

        # Save original dataset
        output_file = RAW_DATA_DIR / "berlin_pm10_raw.csv"
        output_file.write_bytes(response.content)

        print("\nData downloaded successfully!")
        print("Saved to:", output_file)

        # Read and clean CSV
        df = pd.read_csv(
            output_file,
            sep=";",
            encoding="utf-8",
            skiprows=3,
            header=None,
            names=[
                "Date",
                "010 Wedding",
                "042 Neukölln",
                "171 Mitte"
            ]
        )

        # Convert date column
        df["Date"] = pd.to_datetime(
            df["Date"],
            format="%d.%m.%Y",
            errors="coerce"
        )

        # Convert pollution measurements
        stations = ["010 Wedding", "042 Neukölln", "171 Mitte"]

        for station in stations:
            df[station] = pd.to_numeric(
                df[station],
                errors="coerce"
            )

        # Remove invalid dates
        df = df.dropna(subset=["Date"])

        # Save cleaned dataset
        cleaned_file = PROCESSED_DIR / "berlin_pm10_cleaned.csv"
        df.to_csv(cleaned_file, index=False)

        print("\nCleaned Dataset:")
        print(df.head())

        print("\nDataset Shape:", df.shape)

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nCleaned data saved to:", cleaned_file)

        return df

    except requests.RequestException as error:
        print("Download error:", error)

    except Exception as error:
        print("Processing error:", error)


if __name__ == "__main__":
    collect_air_quality_data()
