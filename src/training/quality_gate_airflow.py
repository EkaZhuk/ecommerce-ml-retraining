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

from quality_gate import quality_gate
from registration_guard import check_registration
from model_integrity import calculate_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]

WORKSPACE = PROJECT_ROOT / "airflow_workspace"

PRODUCTION_PATH = (
    PROJECT_ROOT / "models" / "version_1.pkl"
)

VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed_v2" / "validation.csv"
)

EXPECTED_PRODUCTION_HASH = (
    "3fb0e83b4157149abb71c430022e145c40"
    "ec767b688659a2bb27cf6757061384"
)


def run_quality_gate(run_id):

    report_directory = WORKSPACE / "reports" / run_id

    evaluation_path = (
        report_directory / "evaluation_report.json"
    )

    candidate_path = (
        WORKSPACE / "models" / run_id / "candidate_model.pkl"
    )

    with evaluation_path.open(encoding="utf-8") as file:
        evaluation = json.load(file)

    if evaluation["run_id"] != run_id:
        raise RuntimeError("Run ID mismatch.")

    if evaluation["evaluation_status"] != "SUCCESS":
        raise RuntimeError("Evaluation was not successful.")

    candidate_hash = calculate_sha256(candidate_path)
    dataset_hash = calculate_sha256(VALIDATION_PATH)
    production_hash = calculate_sha256(PRODUCTION_PATH)

    if candidate_hash != evaluation["candidate_sha256"]:
        raise RuntimeError("Candidate integrity check failed.")

    if dataset_hash != evaluation["evaluation_dataset_sha256"]:
        raise RuntimeError("Dataset integrity check failed.")

    if production_hash != EXPECTED_PRODUCTION_HASH:
        raise RuntimeError("Production integrity check failed.")

    print("AIRFLOW QUALITY GATE")
    print("-" * 60)
    print(f"Run ID: {run_id}")
    print("Production integrity: PASSED")
    print("Candidate integrity: PASSED")
    print("Dataset integrity: PASSED")

    validation_data = pd.read_csv(VALIDATION_PATH)

    production_model = load_model(
        str(PRODUCTION_PATH.with_suffix(""))
    )

    X = validation_data.drop(columns=["Revenue"])

    y_true = validation_data["Revenue"]

    y_pred = production_model.predict(X)

    positive_index = list(
        production_model.classes_
    ).index(1)

    y_score = production_model.predict_proba(X)[
        :, positive_index
    ]

    production_metrics = {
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

    candidate_metrics = evaluation["metrics"]

    comparison = pd.DataFrame(
        [production_metrics, candidate_metrics],
        index=["Production V1", "Airflow Candidate"],
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string())

    decision = quality_gate(
        production_metrics,
        candidate_metrics,
    )

    for path, expected_hash in [
        (PRODUCTION_PATH, production_hash),
        (candidate_path, candidate_hash),
        (VALIDATION_PATH, dataset_hash),
    ]:
        if calculate_sha256(path) != expected_hash:
            raise RuntimeError(f"File changed: {path}")

    report = {
        **evaluation,
        "candidate_file": candidate_path.name,
        "production_version": 1,
        "production_sha256": production_hash,
        "production_metrics": production_metrics,
        "production_confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "candidate_metrics": candidate_metrics,
        "quality_gate_decision": decision,
        "independent_comparison": False,
        "registration_approved": False,
        "registration_reason": (
            "Independent labeled evaluation data is unavailable."
        ),
    }

    report_path = report_directory / "quality_gate_report.json"

    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    comparison.to_csv(
        report_directory / "production_candidate_comparison.csv"
    )

    registration_allowed = check_registration(
        report_path,
        candidate_path,
    )

    if registration_allowed:
        raise RuntimeError(
            "Unexpected registration approval."
        )

    print("\nQUALITY GATE COMPLETED")
    print(f"Decision: {decision}")
    print(f"Registration allowed: {registration_allowed}")
    print(f"Report: {report_path}")
    print("Production model remains unchanged.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    run_quality_gate(args.run_id)
