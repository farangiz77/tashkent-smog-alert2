
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "merged_daily_data.csv"
MODELS = ROOT / "models"
BACKTEST = ROOT / "data" / "backtesting"
MODELS.mkdir(exist_ok=True)
BACKTEST.mkdir(parents=True, exist_ok=True)

# Load and prepare chronological data
df = pd.read_csv(DATA)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

features = [
    "pm2_5", "temperature", "humidity",
    "precipitation", "wind_speed"
]

# Predict the following day's PM2.5 using today's observations
df["target_next_day"] = df["pm2_5"].shift(-1)
df["target_date"] = df["date"].shift(-1)
data = df.dropna(subset=features + ["target_next_day"]).copy()

X = data[features]
y = data["target_next_day"]

split = int(len(data) * 0.8)
X_train, X_val = X.iloc[:split], X.iloc[split:]
y_train, y_val = y.iloc[:split], y.iloc[split:]

print("TRAINING ROWS:", len(X_train))
print("VALIDATION ROWS:", len(X_val))
print("VALIDATION PERIOD:",
      data["target_date"].iloc[split],
      "to", data["target_date"].iloc[-1])

def regression_metrics(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted))
    }

results = []
trained = {}

# Baseline 1: median prediction
dummy = DummyRegressor(strategy="median")
dummy.fit(X_train, y_train)
pred = dummy.predict(X_val)
results.append({"model": "Dummy Median", **regression_metrics(y_val, pred)})

# Baseline 2: tomorrow equals today's PM2.5
persistence_pred = X_val["pm2_5"].to_numpy()
results.append({
    "model": "Persistence",
    **regression_metrics(y_val, persistence_pred)
})

# Course regression models
estimators = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "kNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=5))
    ]),
    "Decision Tree": Pipeline([
        ("model", DecisionTreeRegressor(max_depth=5, random_state=42))
    ])
}

for name, model in estimators.items():
    model.fit(X_train, y_train)
    prediction = model.predict(X_val)
    metrics = regression_metrics(y_val, prediction)
    results.append({"model": name, **metrics})
    trained[name] = model

# Compare models
results_df = pd.DataFrame(results).sort_values("MAE")
print("\nREGRESSION MODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(BACKTEST / "course_model_comparison_v1.csv", index=False)

# Save best course model (do not overwrite the website's current model)
best_name = min(trained, key=lambda n: next(
    r["MAE"] for r in results if r["model"] == n
))
best_model = trained[best_name]
best_model.fit(X_train, y_train)

joblib.dump(best_model, MODELS / "model_v1.joblib")

best_metrics = next(r for r in results if r["model"] == best_name)
metadata = {
    "version": "v1",
    "model": best_name,
    "task": "next-day PM2.5 regression",
    "features": features,
    "target": "next day's daily mean PM2.5",
    "validation_method": "chronological 80/20 split",
    "validation_start": str(data["target_date"].iloc[split].date()),
    "validation_end": str(data["target_date"].iloc[-1].date()),
    "training_rows": int(len(X_train)),
    "validation_rows": int(len(X_val)),
    "metrics": best_metrics
}
with open(MODELS / "model_v1.json", "w") as f:
    json.dump(metadata, f, indent=4)

# Save 20 largest validation errors for analysis
best_predictions = best_model.predict(X_val)
errors = pd.DataFrame({
    "date": data["target_date"].iloc[split:].dt.strftime("%Y-%m-%d").to_numpy(),
    "actual_pm25": y_val.to_numpy(),
    "predicted_pm25": best_predictions,
    "absolute_error": np.abs(y_val.to_numpy() - best_predictions)
}).sort_values("absolute_error", ascending=False)

errors.head(20).to_csv(
    BACKTEST / "error_analysis_v1.csv", index=False
)

# Unhealthy-day classification: next-day PM2.5 >= 15 µg/m³
y_class = (y >= 15).astype(int)
yc_train, yc_val = y_class.iloc[:split], y_class.iloc[split:]

print("\nUNHEALTHY-DAY CLASSIFICATION (threshold: 15 µg/m³)")
if yc_train.nunique() == 2:
    classifier = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ])
    classifier.fit(X_train, yc_train)
    class_pred = classifier.predict(X_val)

    class_metrics = {
        "accuracy": float(accuracy_score(yc_val, class_pred)),
        "precision": float(precision_score(yc_val, class_pred, zero_division=0)),
        "recall": float(recall_score(yc_val, class_pred, zero_division=0)),
        "f1": float(f1_score(yc_val, class_pred, zero_division=0))
    }
    joblib.dump(classifier, MODELS / "unhealthy_logistic_v1.joblib")
    with open(MODELS / "unhealthy_logistic_v1.json", "w") as f:
        json.dump({
            "version": "v1",
            "threshold_pm25": 15,
            "validation_method": "chronological 80/20 split",
            "metrics": class_metrics
        }, f, indent=4)
    print(class_metrics)
else:
    print("Skipped: training data contains only one class.")

# Record actual experiment runs
experiment_rows = [
    {
        "run": r["model"],
        "validation_method": "chronological 80/20",
        "MAE": r["MAE"],
        "RMSE": r["RMSE"],
        "R2": r["R2"],
        "status": "completed"
    }
    for r in results
]
pd.DataFrame(experiment_rows).to_csv(
    BACKTEST / "experiment_log_v1.csv", index=False
)

print("\nBEST COURSE MODEL:", best_name)
print("SAVED: models/model_v1.joblib")
print("SAVED: models/model_v1.json")
print("SAVED: data/backtesting/course_model_comparison_v1.csv")
print("SAVED: data/backtesting/error_analysis_v1.csv")
print("SAVED: data/backtesting/experiment_log_v1.csv")
print("\nTRAINING COMPLETE")
