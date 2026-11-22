import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data/processed/berlin_air_quality_weather.csv"
PREDICTIONS_FILE = BASE_DIR / "reports/predictions.csv"
MODEL_FILE = BASE_DIR / "reports/model_comparison.csv"

st.set_page_config(
    page_title="Berlin Air Quality Dashboard",
    page_icon="🌍",
    layout="wide"
)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    predictions = pd.read_csv(PREDICTIONS_FILE, parse_dates=["Date"])
    models = pd.read_csv(MODEL_FILE)
    return df, predictions, models

df, predictions, models = load_data()

st.title("🌍 Berlin Air Quality Analysis")
st.subheader("Historical Pollution Analysis and Next-Day PM10 Forecasting")
st.caption("Study period: 2016–2025 | Data: Berlin Air Quality Portal and Open-Meteo")

# Sidebar filters
st.sidebar.header("Dashboard Filters")

years = sorted(df["Date"].dt.year.unique())
selected_years = st.sidebar.multiselect(
    "Select years",
    years,
    default=years
)

filtered_df = df[df["Date"].dt.year.isin(selected_years)].copy()

if filtered_df.empty:
    st.warning("Please select at least one year.")
    st.stop()

# Key metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Average PM10", f"{filtered_df['PM10_Average'].mean():.2f} µg/m³")
col2.metric("Maximum PM10", f"{filtered_df['PM10_Average'].max():.2f} µg/m³")
col3.metric("Average Temperature", f"{filtered_df['Temperature'].mean():.1f} °C")
col4.metric("Average Humidity", f"{filtered_df['Humidity'].mean():.1f} %")

st.divider()

# Historical trend
st.header("1. Historical PM10 Trend")

yearly = (
    filtered_df.assign(Year=filtered_df["Date"].dt.year)
    .groupby("Year")["PM10_Average"]
    .mean()
)

st.line_chart(yearly, x_label="Year", y_label="PM10 (µg/m³)")

# Monthly analysis
st.header("2. Monthly Pollution Patterns")

monthly = (
    filtered_df.assign(Month=filtered_df["Date"].dt.month)
    .groupby("Month")["PM10_Average"]
    .mean()
)

monthly.index = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
][:len(monthly)]

st.bar_chart(monthly, x_label="Month", y_label="Average PM10 (µg/m³)")

# Weather analysis
st.header("3. Weather and PM10 Relationships")

weather_col = st.selectbox(
    "Select weather variable",
    ["Temperature", "Humidity", "Precipitation", "Wind_Speed"]
)

left, right = st.columns(2)

with left:
    st.scatter_chart(
        filtered_df,
        x=weather_col,
        y="PM10_Average",
        x_label=weather_col,
        y_label="PM10 (µg/m³)"
    )

with right:
    correlation = filtered_df[["PM10_Average", weather_col]].corr().iloc[0, 1]
    st.metric(f"Correlation with {weather_col}", f"{correlation:.3f}")

# Correlation heatmap
st.subheader("Weather Correlation Heatmap")

fig, ax = plt.subplots(figsize=(8, 5))
columns = [
    "PM10_Average", "Temperature", "Humidity",
    "Precipitation", "Wind_Speed"
]
sns.heatmap(
    filtered_df[columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax
)
st.pyplot(fig)
plt.close(fig)

# Prediction results
st.header("4. Actual vs Predicted PM10")

st.line_chart(
    predictions.set_index("Date")[["Actual_PM10", "Predicted_PM10"]],
    y_label="PM10 (µg/m³)"
)

# Model comparison
st.header("5. Machine Learning Model Performance")

st.dataframe(models, use_container_width=True, hide_index=True)

best_model = models.loc[models["RMSE"].idxmin()]

st.success(
    f"Best performing model: {best_model['Model']} "
    f"(RMSE: {best_model['RMSE']:.3f})"
)

st.caption(
    "Note: Predictions estimate next-day PM10 using current-day "
    "pollution, weather and historical PM10 features."
)

st.divider()
st.caption("Berlin Air Quality Analysis and Pollution Forecasting | Group Project")
