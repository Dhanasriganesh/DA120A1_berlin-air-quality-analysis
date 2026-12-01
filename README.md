# Berlin Air Quality Analysis and Pollution Forecasting

## 1. Project Overview

This project analyses historical air pollution levels in Berlin, Germany, and investigates how weather conditions relate to PM10 pollution.

It uses historical air quality and weather data from 2016 to 2025, performs exploratory data analysis, and develops machine learning models to predict next-day PM10 levels.

An interactive Streamlit dashboard presents historical trends, weather relationships, and model predictions.

## 2. Project Objectives

- Collect historical PM10 air quality data for Berlin.
- Collect historical weather data for Berlin.
- Clean and combine the datasets.
- Analyse pollution trends and seasonal patterns.
- Investigate relationships between PM10 and weather variables.
- Train and evaluate machine learning models.
- Build an interactive dashboard for visualising the results.

## 3. Data Sources

### Air Quality Data

- Source: [Berlin Air Quality Portal](https://luftdaten.berlin.de/pollution/overview)
- Period: 2016–2025
- Pollutant: PM10
- Monitoring stations:
  - 010 Wedding
  - 042 Neukölln
  - 171 Mitte

### Weather Data

- Source: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- Location: Berlin, Germany
- Period: 2016–2025
- Variables:
  - Temperature
  - Relative humidity
  - Precipitation
  - Wind speed

## 4. Dataset Description

| Dataset | Rows | Columns |
|---|---:|---:|
| Cleaned PM10 dataset | 3,652 | 4 |
| Cleaned weather dataset | 3,652 | 5 |
| Merged dataset | 3,652 | 9 |
| Machine learning dataset | 3,648 | 13 |

The three PM10 station readings are used to calculate the daily average PM10 level.

The air quality and weather datasets are merged using the date column.

## 5. Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Git and GitHub

## 6. Machine Learning

The project predicts next-day PM10 levels using historical PM10 readings, weather variables, and calendar features.

Two machine learning algorithms were trained and compared:

1. Linear Regression
2. Random Forest Regressor

The dataset was split chronologically:
- 80% training data
- 20% testing data

### Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 4.695 | 7.274 | 0.468 |
| Random Forest | 4.703 | 7.517 | 0.432 |

**Best-performing model: Linear Regression**

Linear Regression achieved the lowest MAE and RMSE and the highest R² score on the test dataset.

## 7. Project Structure

```text
DA120A1_berlin-air-quality-analysis/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── berlin_pm10_cleaned.csv
│       ├── berlin_weather_cleaned.csv
│       ├── berlin_air_quality_weather.csv
│       └── berlin_ml_dataset.csv
│
├── models/
│   └── best_pm10_model.pkl
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   │   ├── yearly_pm10_trend.png
│   │   ├── monthly_pm10_trend.png
│   │   ├── correlation_heatmap.png
│   │   └── actual_vs_predicted.png
│   ├── model_comparison.csv
│   └── predictions.csv
│
├── src/
│   ├── data_collection.py
│   ├── weather_collection.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── model_training.py
│   ├── train_model.py
│   └── model_evaluation.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/Dhanasriganesh/DA120A1_berlin-air-quality-analysis.git
```

### Step 2: Open the project directory

```bash
cd DA120A1_berlin-air-quality-analysis
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

## 9. Running the Project

The processed datasets and trained model are included in the repository.

To launch the interactive dashboard:

```bash
streamlit run dashboard/app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

### Re-running the machine learning workflow

To train and compare the models:

```bash
python src/train_model.py
```

To generate prediction results and the evaluation chart:

```bash
python src/model_evaluation.py
```

## 10. Dashboard Features

The Streamlit dashboard provides:

- Historical PM10 pollution trends.
- Monthly pollution pattern analysis.
- Weather and PM10 relationship analysis.
- Weather correlation heatmap.
- Actual versus predicted PM10 comparison.
- Machine learning model performance comparison.
- Year-based data filtering.

## 11. Limitations

- The analysis uses PM10 readings from only three Berlin monitoring stations.
- The station average can be based on different numbers of available station readings.
- The model uses historical observations and current-day weather variables to estimate next-day PM10.
- The model's R² score indicates that a substantial part of PM10 variation remains unexplained.
- Predictions are estimates and should not be treated as official air quality measurements.

## 12. Conclusion

This project combines historical air quality and weather data to analyse Berlin's PM10 pollution patterns and investigate the influence of weather conditions.

Two machine learning models were developed and evaluated. Linear Regression performed slightly better than Random Forest on the chronological test dataset.

The Streamlit dashboard makes the analysis and prediction results accessible through interactive visualisations.

The project demonstrates the use of data collection, data preprocessing, exploratory data analysis, machine learning, model evaluation, and dashboard development in an end-to-end data science workflow.

## 13. Repository

GitHub: https://github.com/Dhanasriganesh/DA120A1_berlin-air-quality-analysis

please follow above steps ..