
import streamlit as st
import pandas as pd
import requests
import joblib
import json
import os
import numpy as np

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Tashkent Smog Alert",
    page_icon="🌫️",
    layout="wide"
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT_DIR, "models", "tashkent_pm25_model.joblib"
)

METADATA_PATH = os.path.join(
    PROJECT_DIR, "models", "model_metadata.json"
)

HISTORY_PATH = os.path.join(
    PROJECT_DIR, "data", "merged_daily_data.csv"
)

PREDICTION_LOG_PATH = os.path.join(PROJECT_DIR, "data", "prediction_logs.csv")

FORECAST_PATH = os.path.join(
    PROJECT_DIR, "data", "forecasts", "ml_forecast_7days.csv"
)

COMPARISON_PATH = os.path.join(
    PROJECT_DIR, "data", "forecasts", "forecast_comparison.csv"
)

METRICS_PATH = os.path.join(
    PROJECT_DIR, "data", "backtesting", "backtest_metrics.csv"
)

MODEL_COMPARISON_PATH = os.path.join(
    PROJECT_DIR, "data", "backtesting", "model_comparison_metrics.csv"
)

HORIZON_METRICS_PATH = os.path.join(
    PROJECT_DIR, "data", "backtesting", "horizon_metrics.csv"
)

LATITUDE = 41.2995
LONGITUDE = 69.2401

# --------------------------------------------------
# DESIGN
# --------------------------------------------------

st.markdown("""

<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    background-color: #0B1B2B !important;
    color: #F1F5F9 !important;
}

[data-testid="stHeader"] {
    background-color: #0B1B2B !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3, h4, p, label,
.stMarkdown, .stText, .stCaption,
[data-testid="stWidgetLabel"] {
    color: #F1F5F9 !important;
}

[data-testid="stMetric"] {
    background-color: #142A43 !important;
    border: 1px solid #284766 !important;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #F1F5F9 !important;
}

.stTabs [data-baseweb="tab-list"] {
    background-color: #142A43 !important;
    border-radius: 10px;
    gap: 6px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #142A43 !important;
    color: #CBD5E1 !important;
}

.stTabs [aria-selected="true"] {
    background-color: #1E3A5F !important;
    color: #FFFFFF !important;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox [data-baseweb="select"],
.stDateInput input {
    background-color: #142A43 !important;
    color: #FFFFFF !important;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: #142A43 !important;
    border-radius: 10px;
}

.stCaption {
    color: #B8C7D9 !important;
}

hr {
    border-color: #284766 !important;
}

[data-testid="stSidebar"] {
    background-color: #10243A !important;
    color: #F1F5F9 !important;
}
</style>

""", unsafe_allow_html=True)

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata


@st.cache_data(ttl=1800)
def load_historical_data():
    df = pd.read_csv(HISTORY_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


@st.cache_data
def load_forecast():
    df = pd.read_csv(FORECAST_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


@st.cache_data(ttl=1800)
def generate_live_forecast():

    try:
        model, _ = load_model()
        historical = load_historical_data()

        historical = historical.sort_values("date").reset_index(drop=True)

        url = "https://api.open-meteo.com/v1/forecast"

        params = {
            "latitude": 41.2995,
            "longitude": 69.2401,
            "daily": (
                "temperature_2m_mean,"
                "relative_humidity_2m_mean,"
                "precipitation_sum,"
                "wind_speed_10m_mean"
            ),
            "past_days": 1,
            "forecast_days": 8,
            "timezone": "Asia/Tashkent"
        }

        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()

        api_data = response.json()

        if not isinstance(api_data, dict) or "daily" not in api_data:
            raise ValueError("Weather API response is missing daily data.")

        daily = api_data["daily"]

        required_fields = [
            "time",
            "temperature_2m_mean",
            "relative_humidity_2m_mean",
            "precipitation_sum",
            "wind_speed_10m_mean"
        ]

        missing_fields = [
            field for field in required_fields if field not in daily
        ]
        if missing_fields:
            raise ValueError(f"Missing API fields: {missing_fields}")

        if not all(len(daily[field]) == len(daily["time"]) for field in required_fields):
            raise ValueError("Weather API returned inconsistent data lengths.")

        weather = pd.DataFrame({
            "date": pd.to_datetime(daily["time"]),
            "temperature": daily["temperature_2m_mean"],
            "humidity": daily["relative_humidity_2m_mean"],
            "precipitation": daily["precipitation_sum"],
            "wind_speed": daily["wind_speed_10m_mean"]
        }).set_index("date")

        numeric_columns = [
            "temperature", "humidity", "precipitation", "wind_speed"
        ]
        weather[numeric_columns] = weather[numeric_columns].apply(
            pd.to_numeric, errors="coerce"
        )

        if weather[numeric_columns].isna().any().any():
            raise ValueError("Weather API returned missing or non-numeric values.")

        if not np.isfinite(weather[numeric_columns].to_numpy()).all():
            raise ValueError("Weather API returned non-finite values.")

        if not weather["humidity"].between(0, 100).all():
            raise ValueError("Humidity must be between 0 and 100 percent.")

        if (weather[["precipitation", "wind_speed"]] < 0).any().any():
            raise ValueError("Precipitation and wind speed cannot be negative.")

        if historical.empty or "pm2_5" not in historical.columns:
            raise ValueError("Historical PM2.5 data is unavailable.")

        historical["pm2_5"] = pd.to_numeric(
            historical["pm2_5"], errors="coerce"
        )
        if historical["pm2_5"].isna().any() or not np.isfinite(
            historical["pm2_5"].to_numpy()
        ).all():
            raise ValueError("Historical PM2.5 data contains invalid values.")

        if len(historical) < 7:
            raise ValueError("At least 7 historical days are required.")

        pm_values = historical["pm2_5"].astype(float).tolist()
        last_date = historical["date"].max()

        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=7,
            freq="D"
        )

        feature_names = [
            "pm25_lag_1",
            "pm25_lag_2",
            "pm25_lag_7",
            "pm25_rolling_7",
            "temperature_previous",
            "humidity_previous",
            "precipitation_previous",
            "wind_speed_previous"
        ]

        predictions = []

        for target_date in forecast_dates:

            previous_date = target_date - pd.Timedelta(days=1)

            if previous_date == last_date:
                previous_weather = historical.iloc[-1]
            else:
                previous_weather = weather.loc[previous_date]

            features = pd.DataFrame([{
                "pm25_lag_1": pm_values[-1],
                "pm25_lag_2": pm_values[-2],
                "pm25_lag_7": pm_values[-7],
                "pm25_rolling_7": np.mean(pm_values[-7:]),
                "temperature_previous": previous_weather["temperature"],
                "humidity_previous": previous_weather["humidity"],
                "precipitation_previous": previous_weather["precipitation"],
                "wind_speed_previous": previous_weather["wind_speed"]
            }], columns=feature_names)

            prediction = max(0, float(model.predict(features)[0]))

            # Prediction logging
            try:
                os.makedirs(os.path.dirname(PREDICTION_LOG_PATH), exist_ok=True)

                model_version = "current"
                if os.path.exists(METADATA_PATH):
                    with open(METADATA_PATH, "r") as metadata_file:
                        metadata = json.load(metadata_file)
                    model_version = str(
                        metadata.get("version",
                        metadata.get("model_version", "current"))
                    )

                log_entry = pd.DataFrame([{
                    "prediction_time_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "target_date": str(target_date.date()),
                    "input_features": json.dumps(
                        features.iloc[0].to_dict(), default=str
                    ),
                    "predicted_pm25": round(prediction, 2),
                    "model_version": model_version
                }])

                log_entry.to_csv(
                    PREDICTION_LOG_PATH,
                    mode="a",
                    header=not os.path.exists(PREDICTION_LOG_PATH),
                    index=False
                )
            except Exception as log_error:
                print(f"Prediction logging warning: {log_error}")

            predictions.append({
                "date": target_date,
                "predicted_pm25": round(prediction, 2)
            })

            pm_values.append(prediction)

        forecast = pd.DataFrame(predictions)

        os.makedirs(os.path.dirname(FORECAST_PATH), exist_ok=True)
        forecast.to_csv(FORECAST_PATH, index=False)

        return forecast

    except Exception as e:
        import traceback

        error_path = os.path.join(
            PROJECT_DIR, "data", "live_forecast_error.txt"
        )
        os.makedirs(os.path.dirname(error_path), exist_ok=True)

        with open(error_path, "a") as error_file:
            error_file.write("\\n--- LIVE FORECAST ERROR ---\\n")
            error_file.write(traceback.format_exc())
            error_file.write("\\n")

        st.warning(
            f"Live forecast unavailable. Using last saved forecast. Error: {e}"
        )
        return load_forecast()


@st.cache_data
def load_comparison():
    df = pd.read_csv(COMPARISON_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


@st.cache_data
def load_backtest_metrics():
    return pd.read_csv(METRICS_PATH)


@st.cache_data
def load_model_comparison():
    return pd.read_csv(MODEL_COMPARISON_PATH)


@st.cache_data
def load_horizon_metrics():
    return pd.read_csv(HORIZON_METRICS_PATH)


@st.cache_data(ttl=1800)
def get_current_air_quality():
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "current": "pm2_5",
        "timezone": "Asia/Tashkent"
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    current = response.json()["current"]

    return current["time"], current["pm2_5"]


@st.cache_data(ttl=1800)
def get_current_weather():
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "precipitation,wind_speed_10m,weather_code"
        ),
        "timezone": "Asia/Tashkent"
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    return response.json()["current"]


# --------------------------------------------------
# AIR QUALITY STATUS
# --------------------------------------------------

def get_status(value):

    if value <= 9:
        return "Good 🟢"

    elif value <= 35.4:
        return "Moderate 🟡"

    elif value <= 55.4:
        return "Unhealthy for Sensitive Groups 🟠"

    elif value <= 125.4:
        return "Unhealthy 🔴"

    elif value <= 225.4:
        return "Very Unhealthy 🟣"

    return "Hazardous ⚫"


def get_weather_description(code):

    descriptions = {
        0: "Clear sky ☀️",
        1: "Mainly clear 🌤️",
        2: "Partly cloudy ⛅",
        3: "Overcast ☁️",
        45: "Fog 🌫️",
        48: "Fog 🌫️",
        51: "Light drizzle 🌦️",
        53: "Moderate drizzle 🌦️",
        55: "Dense drizzle 🌧️",
        61: "Light rain 🌧️",
        63: "Moderate rain 🌧️",
        65: "Heavy rain 🌧️",
        71: "Light snow ❄️",
        73: "Moderate snow ❄️",
        75: "Heavy snow ❄️",
        80: "Rain showers 🌦️",
        81: "Moderate rain showers 🌧️",
        82: "Heavy rain showers 🌧️",
        95: "Thunderstorm ⛈️",
        96: "Thunderstorm with hail ⛈️",
        99: "Severe thunderstorm ⛈️"
    }

    return descriptions.get(code, "Weather unavailable")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🌫️ Tashkent Smog Alert")

st.markdown(
    "### Air Quality Monitoring and PM2.5 Prediction System"
)

st.caption(
    "Real-time air quality monitoring | "
    "Machine Learning | 7-Day Forecast"
)

st.divider()


# --------------------------------------------------


@st.cache_data(ttl=1800)
def generate_comparison(forecast):
    """Compare ML with complete daily Open-Meteo PM2.5 forecasts."""

    empty = pd.DataFrame(columns=[
        "date", "predicted_pm25", "open_meteo_pm25", "difference"
    ])

    try:
        url = "https://air-quality-api.open-meteo.com/v1/air-quality"

        params = {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "hourly": "pm2_5",
            "forecast_days": 7,
            "timezone": "Asia/Tashkent"
        }

        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()

        hourly = response.json()["hourly"]

        air_quality = pd.DataFrame({
            "time": pd.to_datetime(hourly["time"]),
            "open_meteo_pm25": hourly["pm2_5"]
        })

        air_quality["date"] = air_quality["time"].dt.normalize()

        daily = air_quality.groupby("date").agg(
            open_meteo_pm25=("open_meteo_pm25", "mean"),
            available_hours=("open_meteo_pm25", "count")
        ).reset_index()

        daily.loc[
            daily["available_hours"] != 24,
            "open_meteo_pm25"
        ] = np.nan

        ml = forecast[["date", "predicted_pm25"]].copy()
        ml["date"] = pd.to_datetime(ml["date"]).dt.normalize()

        comparison = pd.merge(
            ml, daily, on="date", how="left"
        )

        comparison["difference"] = (
            comparison["predicted_pm25"]
            - comparison["open_meteo_pm25"]
        )

        return comparison

    except Exception as e:
        st.warning(f"Open-Meteo comparison unavailable: {e}")
        return empty


try:

    model, metadata = load_model()

    historical = load_historical_data()
    forecast = generate_live_forecast()
    comparison = generate_comparison(forecast)
    model_comparison = load_model_comparison()
    horizon_metrics = load_horizon_metrics()

    current_time, current_pm25 = get_current_air_quality()
    weather = get_current_weather()

    # FOUR MAIN DASHBOARD TABS
    tab_overview, tab_forecast, tab_analytics, tab_performance = st.tabs([
        "🏠 Overview",
        "📅 Forecast",
        "📊 Analytics",
        "🧪 Model Performance"
    ])

    with tab_overview:
        # WEATHER OVERVIEW

        st.header("🌤️ Current Weather Conditions")

        st.info(get_weather_description(weather["weather_code"]))

        w1, w2, w3, w4 = st.columns(4)

        w1.metric(
            "Temperature",
            f"{weather['temperature_2m']} °C"
        )

        w2.metric(
            "Humidity",
            f"{weather['relative_humidity_2m']} %"
        )

        w3.metric(
            "Wind Speed",
            f"{weather['wind_speed_10m']} km/h"
        )

        w4.metric(
            "Precipitation",
            f"{weather['precipitation']} mm"
        )

        st.caption("Current weather conditions in Tashkent")

        st.divider()

        # AIR QUALITY

        st.header("🌍 Air Quality Overview")

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Current PM2.5",
                f"{current_pm25:.2f} µg/m³"
            )

            st.write("Status:", get_status(current_pm25))

            st.caption(f"API reading: {current_time}")

        with c2:

            next_prediction = forecast.iloc[0]

            st.metric(
                "Next-Day ML Prediction",
                f"{next_prediction['predicted_pm25']:.2f} µg/m³"
            )

            st.write(
                "Status:",
                get_status(next_prediction["predicted_pm25"])
            )

            st.caption(
                f"Prediction date: {next_prediction['date']:%d %B %Y}"
            )

        st.divider()


    with tab_forecast:
        # SEVEN DAY FORECAST TABLE
        st.header("📅 7-Day PM2.5 Forecast")

        forecast_table = forecast.copy()
        forecast_table["Air Quality Status"] = (
            forecast_table["predicted_pm25"].apply(get_status)
        )
        forecast_table["date"] = forecast_table["date"].dt.strftime("%Y-%m-%d")
        forecast_table = forecast_table.rename(columns={
            "date": "Date",
            "predicted_pm25": "Predicted PM2.5 (µg/m³)"
        })

        st.dataframe(
            forecast_table,
            use_container_width=True,
            hide_index=True
        )

        st.divider()


    with tab_analytics:
        # HISTORICAL DATA + FORECAST

        st.header("📊 Air Quality Analytics")

        # Prepare historical and forecast data
        period_days = st.selectbox(
            "Historical period",
            options=[30, 90, 365],
            index=1,
            format_func=lambda x: f"Last {x} days"
        )

        recent = historical.tail(period_days)[["date", "pm2_5"]].copy()
        recent = recent.rename(columns={"pm2_5": "Historical PM2.5"})

        future = forecast[["date", "predicted_pm25"]].copy()
        future = future.rename(columns={"predicted_pm25": "ML Forecast"})

        chart = pd.merge(recent, future, on="date", how="outer")
        chart = chart.sort_values("date").set_index("date")

        comparison_chart = comparison.set_index("date")
        available_columns = [
            column for column in ["predicted_pm25", "open_meteo_pm25"]
            if column in comparison_chart.columns
        ]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Historical Data and 7-Day Forecast")
            st.line_chart(chart, use_container_width=True)
            st.caption("Historical measurements and experimental ML forecasts.")

        with col2:
            st.subheader("ML vs Open-Meteo Forecast")
            st.line_chart(
                comparison_chart[available_columns],
                use_container_width=True
            )
            if "difference" in comparison.columns:
                valid = comparison.dropna(subset=["difference"])
                if not valid.empty:
                    mean_difference = valid["difference"].abs().mean()
                    st.metric(
                        "Mean Absolute Forecast Difference",
                        f"{mean_difference:.2f} µg/m³"
                    )
            st.caption("Forecast comparison, not ground-truth accuracy.")

        # FEATURE IMPORTANCE
        st.divider()
        st.subheader("🔍 Model Feature Importance")

        feature_names = list(model.feature_names_in_)
        feature_values = list(model.feature_importances_)

        feature_labels = {
            "pm25_lag_1": "PM2.5 — previous day",
            "pm25_lag_2": "PM2.5 — 2 days ago",
            "pm25_lag_7": "PM2.5 — 7 days ago",
            "pm25_rolling_7": "PM2.5 — 7-day average",
            "temperature_previous": "Previous-day temperature",
            "humidity_previous": "Previous-day humidity",
            "precipitation_previous": "Previous-day precipitation",
            "wind_speed_previous": "Previous-day wind speed"
        }

        feature_importance = pd.DataFrame({
            "Feature": [
                feature_labels.get(name, name)
                for name in feature_names
            ],
            "Importance (%)": [
                value * 100 for value in feature_values
            ]
        }).sort_values("Importance (%)", ascending=False)

        fi_col1, fi_col2 = st.columns([3, 2])

        with fi_col1:
            st.markdown("**Relative importance of model features**")
            st.bar_chart(
                feature_importance.set_index("Feature"),
                use_container_width=True
            )

        with fi_col2:
            st.markdown("**Feature importance values**")
            st.dataframe(
                feature_importance.round(2),
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Feature importance represents each feature's relative "
            "contribution to the Gradient Boosting model. "
            "It does not establish causation."
        )

        # RECENT DATA

        st.header("📊 Recent Historical Measurements")

        st.dataframe(
            historical.tail(10).sort_values(
                "date", ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )


    with tab_performance:
        st.subheader("Seven-Day Model Accuracy Comparison")

        mae_chart = horizon_metrics.pivot(
            index="Horizon",
            columns="Model",
            values="MAE"
        ).sort_index()

        rmse_chart = horizon_metrics.pivot(
            index="Horizon",
            columns="Model",
            values="RMSE"
        ).sort_index()

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("**MAE by Forecast Horizon**")
            st.line_chart(mae_chart, use_container_width=True)
            st.caption("Lower MAE indicates better prediction accuracy.")

        with chart_col2:
            st.markdown("**RMSE by Forecast Horizon**")
            st.line_chart(rmse_chart, use_container_width=True)
            st.caption("Lower RMSE indicates fewer large prediction errors.")

        st.caption(
            "Comparison includes Gradient Boosting, SARIMAX, "
            "Persistence and Seasonal Naive."
        )

        st.divider()

        # BACKTESTING METRICS
        st.header("🧪 Model Performance — Historical Backtesting")

        st.write(
            "Corrected recursive 7-day rolling-origin backtesting. "
            "Validation period: 31 December 2025 – 2 December 2026."
        )

        gb = model_comparison[
            model_comparison["Model"] == "Gradient Boosting"
        ].iloc[0]

        sarimax = model_comparison[
            model_comparison["Model"] == "SARIMAX"
        ].iloc[0]

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Gradient Boosting MAE", f"{gb['MAE']:.3f}")
        p2.metric("Gradient Boosting RMSE", f"{gb['RMSE']:.3f}")
        p3.metric("SARIMAX MAE", f"{sarimax['MAE']:.3f}")
        p4.metric("SARIMAX RMSE", f"{sarimax['RMSE']:.3f}")

        st.subheader("Overall Comparison — All Models")

        display_comparison = model_comparison.copy()
        display_comparison["MAE"] = display_comparison["MAE"].round(3)
        display_comparison["RMSE"] = display_comparison["RMSE"].round(3)

        st.dataframe(
            display_comparison.sort_values("MAE"),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Validation Setup")

        info1, info2, info3 = st.columns(3)
        info1.metric("Forecast Origins", "25")
        info2.metric("Forecast Horizon", "7 days")
        info3.metric("Predictions per Model", "175")

        st.caption(
            "MAE and RMSE are measured in µg/m³. Lower values are better. "
            "Validation uses historical Open-Meteo PM2.5 estimates and "
            "historical weather observations, not independent ground-station "
            "measurements. Operational accuracy may differ."
        )

        st.divider()

        # MODEL INFORMATION

        st.header("🤖 Machine Learning Model Information")

        m1, m2, m3 = st.columns(3)

        m1.metric("Model", metadata["model"])

        m2.metric(
            "Number of Features",
            len(metadata["features"])
        )

        m3.metric(
            "Historical Observations",
            len(historical)
        )

        with st.expander("View model details"):

            st.write("Prediction target:", metadata["target"])

            st.write("Features:")

            st.write(metadata["features"])

        st.divider()

except Exception as error:

    st.error("Unable to load dashboard data.")

    st.exception(error)


# --------------------------------------------------
# FOOTER AND REFRESH
# --------------------------------------------------

st.divider()

if st.button("🔄 Refresh Dashboard"):

    st.cache_data.clear()
    st.rerun()

st.caption(
    "Tashkent Smog Alert | Air Quality Monitoring "
    "and Machine Learning Prediction System"
)
