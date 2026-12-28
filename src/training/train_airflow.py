from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import hashlib
import json

import pandas as pd
import mlflow

from pycaret.classification import (
    setup,
    compare_models,
    pull,
    save_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed_v2"

WORKSPACE = PROJECT_ROOT / "airflow_workspace"

MODELS_PATH = WORKSPACE / "models"
REPORTS_PATH = WORKSPACE / "reports"
MLRUNS_PATH = WORKSPACE / "mlruns"

TRAIN_PATH = DATA_PATH / "train.csv"
VALIDATION_PATH = DATA_PATH / "validation.csv"


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def train_model():

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_" + uuid4().hex[:8]
    )

    print("AIRFLOW MODEL RETRAINING")
    print("-" * 60)
    print(f"Run ID: {run_id}")

    for directory in [MODELS_PATH, REPORTS_PATH, MLRUNS_PATH]:
        directory.mkdir(parents=True, exist_ok=True)

    model_directory = MODELS_PATH / run_id
    report_directory = REPORTS_PATH / run_id

    model_directory.mkdir(exist_ok=False)
    report_directory.mkdir(exist_ok=False)

    mlflow.set_tracking_uri(MLRUNS_PATH.as_uri())

    print(f"MLflow URI: {mlflow.get_tracking_uri()}")

    train_hash = calculate_sha256(TRAIN_PATH)
    validation_hash = calculate_sha256(VALIDATION_PATH)

    train_data = pd.read_csv(TRAIN_PATH)
    validation_data = pd.read_csv(VALIDATION_PATH)

    print(f"Training rows: {len(train_data)}")
    print(f"Validation rows: {len(validation_data)}")

    setup(
        data=train_data,
        test_data=validation_data,
        target="Revenue",
        index=False,
        session_id=42,
        fold=5,
        n_jobs=1,
        fix_imbalance=True,
        log_experiment=True,
        experiment_name="airflow_ecommerce_retraining",
        verbose=False,
    )

    best_model = compare_models(
        sort="AUC",
        include=["lr", "dt", "rf", "gbc"],
        errors="raise",
        verbose=True,
    )

    results = pull()

    if results.empty:
        raise RuntimeError("Model comparison returned no results.")

    print("\nMODEL COMPARISON")
    print(results)

    results.to_csv(
        report_directory / "model_comparison.csv"
    )

    model_path = model_directory / "candidate_model"

    save_model(best_model, str(model_path))

    candidate_file = model_path.with_suffix(".pkl")

    if calculate_sha256(TRAIN_PATH) != train_hash:
        raise RuntimeError("Training dataset changed.")

    if calculate_sha256(VALIDATION_PATH) != validation_hash:
        raise RuntimeError("Validation dataset changed.")

    report = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "training_status": "SUCCESS",
        "training_mode": "DEMONSTRATION",
        "model_type": type(best_model).__name__,
        "model_parameters": best_model.get_params(),
        "candidate_file": str(candidate_file.relative_to(WORKSPACE)),
        "candidate_sha256": calculate_sha256(candidate_file),
        "training_rows": len(train_data),
        "validation_rows": len(validation_data),
        "training_sha256": train_hash,
        "validation_sha256": validation_hash,
        "selection_metric": "AUC",
        "mlflow_tracking_uri": mlflow.get_tracking_uri(),
        "mlflow_experiment": "airflow_ecommerce_retraining",
        "quality_gate_decision": "NOT_EVALUATED",
        "independent_comparison": False,
        "registration_approved": False,
    }

    report_path = report_directory / "training_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=str)

    print("\nAIRFLOW TRAINING COMPLETED")
    print(f"Run ID: {run_id}")
    print(f"Candidate: {candidate_file}")
    print(f"Report: {report_path}")
    print("Quality Gate: NOT_EVALUATED")
    print("Registration approved: False")
    print("Production model remains unchanged.")


if __name__ == "__main__":
    train_model()
