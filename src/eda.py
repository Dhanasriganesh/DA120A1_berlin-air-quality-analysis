
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "berlin_air_quality_weather.csv"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE, parse_dates=["Date"])

sns.set_theme(style="whitegrid")

print("Dataset Overview")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

# 1. Yearly Average PM10
df["Year"] = df["Date"].dt.year
yearly_pm10 = df.groupby("Year")["PM10_Average"].mean()

plt.figure(figsize=(10, 5))
yearly_pm10.plot(marker="o")
plt.title("Yearly Average PM10 Levels in Berlin (2016–2025)")
plt.xlabel("Year")
plt.ylabel("PM10 (µg/m³)")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "yearly_pm10_trend.png", dpi=300)
plt.close()

# 2. Monthly Average PM10
df["Month"] = df["Date"].dt.month
monthly_pm10 = df.groupby("Month")["PM10_Average"].mean()

plt.figure(figsize=(10, 5))
monthly_pm10.plot(kind="bar")
plt.title("Monthly Average PM10 Levels in Berlin")
plt.xlabel("Month")
plt.ylabel("PM10 (µg/m³)")
plt.xticks(
    range(12),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    rotation=0
)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "monthly_pm10_trend.png", dpi=300)
plt.close()

# 3. Correlation Heatmap
correlation_columns = [
    "PM10_Average",
    "Temperature",
    "Humidity",
    "Precipitation",
    "Wind_Speed"
]

plt.figure(figsize=(9, 6))
sns.heatmap(
    df[correlation_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Between PM10 and Weather Variables")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

print("\nAll EDA charts generated successfully!")
print("Saved in:", FIGURES_DIR)
