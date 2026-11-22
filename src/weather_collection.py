
import requests
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

URL = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": 52.52,
    "longitude": 13.405,
    "start_date": "2016-01-02",
    "end_date": "2025-12-31",
    "daily": [
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_mean"
    ],
    "timezone": "Europe/Berlin"
}

def collect_weather_data():
    print("Downloading Berlin historical weather data...")

    try:
        response = requests.get(URL, params=params, timeout=120)
        response.raise_for_status()

        data = response.json()
        df = pd.DataFrame(data["daily"])

        df.rename(columns={
            "time": "Date",
            "temperature_2m_mean": "Temperature",
            "relative_humidity_2m_mean": "Humidity",
            "precipitation_sum": "Precipitation",
            "wind_speed_10m_mean": "Wind_Speed"
        }, inplace=True)

        df["Date"] = pd.to_datetime(df["Date"])

        df.to_csv(RAW_DIR / "berlin_weather_raw.csv", index=False)
        df.to_csv(PROCESSED_DIR / "berlin_weather_cleaned.csv", index=False)

        print("\nWeather data downloaded successfully!")
        print(df.head())
        print("\nDataset shape:", df.shape)
        print("\nMissing values:")
        print(df.isnull().sum())

    except Exception as error:
        print("Error collecting weather data:", error)


if __name__ == "__main__":
    collect_weather_data()
