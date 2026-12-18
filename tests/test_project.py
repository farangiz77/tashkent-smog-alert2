
import ast
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


PROJECT = Path("/content/drive/MyDrive/Tashkent_Smog_Alert")


def load_function(filename, function_name, namespace):
    path = PROJECT / filename
    source = path.read_text()
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, filename, "exec"), namespace)
            return namespace[function_name]

    raise AssertionError(f"Function not found: {function_name}")


def test_regression_metrics():
    fn = load_function(
        "train.py",
        "regression_metrics",
        {
            "np": np,
            "mean_absolute_error": mean_absolute_error,
            "mean_squared_error": mean_squared_error,
            "r2_score": r2_score
        }
    )

    result = fn([1, 2, 3], [1, 2, 4])

    assert result["MAE"] == pytest.approx(1 / 3)
    assert result["RMSE"] == pytest.approx(np.sqrt(1 / 3))
    assert result["R2"] == pytest.approx(0.5)


@pytest.mark.parametrize("value, expected", [
    (0, "Good 🟢"),
    (9, "Good 🟢"),
    (9.1, "Moderate 🟡"),
    (35.4, "Moderate 🟡"),
    (35.5, "Unhealthy for Sensitive Groups 🟠"),
    (55.5, "Unhealthy 🔴"),
    (125.5, "Very Unhealthy 🟣"),
    (225.5, "Hazardous ⚫"),
])
def test_get_status(value, expected):
    fn = load_function("app.py", "get_status", {})
    assert fn(value) == expected


def test_promotion_approved(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    v1 = {
        "validation_start": "2026-05-15",
        "validation_end": "2026-12-17",
        "metrics": {"MAE": 5.0}
    }
    v2 = {
        "validation_start": "2026-05-15",
        "validation_end": "2026-12-17",
        "metrics": {"MAE": 4.0}
    }

    v1_path = tmp_path / "v1.json"
    v2_path = tmp_path / "v2.json"
    model_path = tmp_path / "candidate.joblib"

    v1_path.write_text(json.dumps(v1))
    v2_path.write_text(json.dumps(v2))
    model_path.write_bytes(b"test model")

    fn = load_function(
        "promote_model.py",
        "promote",
        {"json": json, "shutil": shutil, "MODELS": models_dir}
    )

    assert fn(v1_path, v2_path, model_path) is True
    assert (models_dir / "model_v2_promoted.joblib").read_bytes() == b"test model"


def test_promotion_rejected(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    v1 = {
        "validation_start": "2026-05-15",
        "validation_end": "2026-12-17",
        "metrics": {"MAE": 4.0}
    }
    v2 = {
        "validation_start": "2026-05-15",
        "validation_end": "2026-12-17",
        "metrics": {"MAE": 5.0}
    }

    v1_path = tmp_path / "v1.json"
    v2_path = tmp_path / "v2.json"
    model_path = tmp_path / "candidate.joblib"

    v1_path.write_text(json.dumps(v1))
    v2_path.write_text(json.dumps(v2))
    model_path.write_bytes(b"test model")

    fn = load_function(
        "promote_model.py",
        "promote",
        {"json": json, "shutil": shutil, "MODELS": models_dir}
    )

    assert fn(v1_path, v2_path, model_path) is False
    assert not (models_dir / "model_v2_promoted.joblib").exists()


def test_promotion_rejects_different_validation_dates(tmp_path):
    v1_path = tmp_path / "v1.json"
    v2_path = tmp_path / "v2.json"
    model_path = tmp_path / "candidate.joblib"

    v1_path.write_text(json.dumps({
        "validation_start": "2026-05-15",
        "validation_end": "2026-12-17",
        "metrics": {"MAE": 5.0}
    }))
    v2_path.write_text(json.dumps({
        "validation_start": "2026-06-01",
        "validation_end": "2026-12-17",
        "metrics": {"MAE": 4.0}
    }))

    fn = load_function(
        "promote_model.py",
        "promote",
        {"json": json, "shutil": shutil, "MODELS": tmp_path / "models"}
    )

    with pytest.raises(ValueError, match="Validation start dates differ"):
        fn(v1_path, v2_path, model_path)
