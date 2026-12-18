
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

def promote(v1_metrics, v2_metrics, v2_model):
    with open(v1_metrics) as f:
        v1 = json.load(f)
    with open(v2_metrics) as f:
        v2 = json.load(f)

    if v1.get("validation_start") != v2.get("validation_start"):
        raise ValueError("Validation start dates differ.")
    if v1.get("validation_end") != v2.get("validation_end"):
        raise ValueError("Validation end dates differ.")

    v1_mae = float(v1["metrics"]["MAE"])
    v2_mae = float(v2["metrics"]["MAE"])

    print("V1 MAE:", v1_mae)
    print("V2 MAE:", v2_mae)

    if v2_mae < v1_mae:
        destination = MODELS / "model_v2_promoted.joblib"
        shutil.copy2(v2_model, destination)
        print("PROMOTION APPROVED:", destination)
        return True

    print("PROMOTION REJECTED: V2 did not improve MAE.")
    return False

if __name__ == "__main__":
    print("Promotion gate ready.")
    print("Usage: import promote_model and call promote()")
