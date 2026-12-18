# Tashkent Smog Alert

Streamlit application for air quality monitoring and next-day PM2.5 forecasting in Tashkent, Uzbekistan.

## Features
- Current air quality and weather
- Next-day PM2.5 prediction
- Seven-day forecast
- Historical analytics
- Model performance comparison
- Prediction logging
- Candidate model promotion gate

## Installation
Install dependencies: `pip install -r requirements.txt`

## Run application
`streamlit run app.py`

## Train models
`python train.py`

Training uses chronological 80/20 validation and compares Dummy Median, Persistence, Linear Regression, kNN and Decision Tree.

## Run automated tests
`python -m pytest -v tests/`

## Prediction logs
Predictions are recorded in `data/prediction_logs.csv` with UTC timestamp, target date, input features, predicted PM2.5 and model version.

## Model promotion
`promote_model.py` compares validation date ranges and approves a candidate only when its MAE is lower.

## Docker
Build: `docker build -t tashkent-smog-alert .`
Run: `docker run --rm -p 8501:8501 tashkent-smog-alert`

## Data source
Live weather and air quality data are retrieved from Open-Meteo.

## Validation limitations
The current model uses chronological 80/20 validation. A separate untouched final test set, external user testing and feedback-based retraining require additional evidence.
