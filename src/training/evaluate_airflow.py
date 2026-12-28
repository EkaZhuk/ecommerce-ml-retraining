from pathlib import Path
import argparse
import json

import pandas as pd

from pycaret.classification import load_model, predict_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from train_airflow import calculate_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]

WORKSPACE = PROJECT_ROOT / "airflow_workspace"

VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed_v2" / "validation.csv"
)


def evaluate_candidate(run_id):

    report_directory = WORKSPACE / "reports" / run_id

    training_report_path = report_directory / "training_report.json"

    with training_report_path.open(encoding="utf-8") as file:
        training_report = json.load(file)

    if training_report["run_id"] != run_id:
        raise ValueError("Run ID mismatch.")

    if training_report["training_status"] != "SUCCESS":
        raise RuntimeError("Training was not successful.")

    candidate_path = (
        WORKSPACE / "models" / run_id / "candidate_model.pkl"
    )

    candidate_hash = calculate_sha256(candidate_path)
    validation_hash = calculate_sha256(VALIDATION_PATH)

    if candidate_hash != training_report["candidate_sha256"]:
        raise RuntimeError("Candidate integrity check failed.")

    if validation_hash != training_report["validation_sha256"]:
        raise RuntimeError("Validation dataset integrity check failed.")

    print("AIRFLOW MODEL EVALUATION")
    print("-" * 60)
    print(f"Run ID: {run_id}")
    print("Model integrity: PASSED")
    print("Dataset integrity: PASSED")

    validation_data = pd.read_csv(VALIDATION_PATH)

    model = load_model(
        str(candidate_path.with_suffix(""))
    )

    predictions = predict_model(
        model,
        data=validation_data,
        raw_score=True,
        verbose=False,
    )

    y_true = validation_data["Revenue"]
    y_pred = predictions["prediction_label"]
    y_score = predictions["prediction_score_1"]

    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(
            y_true, y_pred, zero_division=0
        )),
        "Recall": float(recall_score(
            y_true, y_pred, zero_division=0
        )),
        "F1-score": float(f1_score(
            y_true, y_pred, zero_division=0
        )),
        "ROC-AUC": float(roc_auc_score(y_true, y_score)),
    }

    matrix = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).tolist()

    if calculate_sha256(candidate_path) != candidate_hash:
        raise RuntimeError("Candidate changed during evaluation.")

    if calculate_sha256(VALIDATION_PATH) != validation_hash:
        raise RuntimeError("Dataset changed during evaluation.")

    report = {
        "run_id": run_id,
        "evaluation_status": "SUCCESS",
        "evaluation_mode": "DEMONSTRATION",
        "candidate_sha256": candidate_hash,
        "model_integrity": "PASSED",
        "dataset_integrity": "PASSED",
        "evaluation_dataset": "validation.csv",
        "evaluation_dataset_sha256": validation_hash,
        "evaluation_rows": len(validation_data),
        "metrics": metrics,
        "confusion_matrix": matrix,
        "quality_gate_decision": "NOT_EVALUATED",
        "independent_comparison": False,
        "registration_approved": False,
    }

    report_path = report_directory / "evaluation_report.json"

    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nMODEL METRICS")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nConfusion matrix:")
    print(matrix)

    print("\nEVALUATION COMPLETED")
    print(f"Report: {report_path}")
    print("Independent comparison: False")
    print("Registration approved: False")

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    evaluate_candidate(args.run_id)
