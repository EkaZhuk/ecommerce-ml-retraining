
from pathlib import Path
import json

import pandas as pd

from compare_versions import evaluate_version
from model_integrity import (
    calculate_sha256,
    verify_model_integrity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VALIDATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed_v2"
    / "validation.csv"
)

MODELS_PATH = PROJECT_ROOT / "models"

CANDIDATE_PATH = MODELS_PATH / "version_3.pkl"

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "version_3_validation.txt"
)

JSON_REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "version_3_validation.json"
)


def evaluate_candidate():

    print("Loading validation data...")

    # Calculate dataset hash before loading
    dataset_hash = calculate_sha256(
        VALIDATION_PATH
    )

    validation_data = pd.read_csv(VALIDATION_PATH)

    print(f"Validation rows: {len(validation_data)}")
    print(f"Validation SHA256: {dataset_hash}")

    # Calculate model hash before evaluation
    candidate_hash = calculate_sha256(
        CANDIDATE_PATH
    )

    print(f"\nCandidate SHA256: {candidate_hash}")

    # Evaluate candidate model
    metrics, matrix = evaluate_version(
        "Version 3",
        CANDIDATE_PATH.with_suffix(""),
        validation_data,
    )

    # Verify model integrity
    if not verify_model_integrity(
        CANDIDATE_PATH,
        candidate_hash,
    ):
        raise RuntimeError(
            "Candidate model changed during evaluation."
        )

    print("\nModel integrity: PASSED")

    # Verify dataset integrity
    if not verify_model_integrity(
        VALIDATION_PATH,
        dataset_hash,
    ):
        raise RuntimeError(
            "Validation dataset changed during evaluation."
        )

    print("Dataset integrity: PASSED")

    # Create report directory
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save TXT evaluation report
    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("CANDIDATE VALIDATION REPORT\n\n")

        file.write(
            f"Candidate file: {CANDIDATE_PATH.name}\n"
        )

        file.write(
            f"SHA256: {candidate_hash}\n"
        )

        file.write(
            "Model integrity: PASSED\n"
        )

        file.write(
            "Evaluation dataset: validation.csv\n"
        )

        file.write(
            f"Dataset SHA256: {dataset_hash}\n"
        )

        file.write(
            "Dataset integrity: PASSED\n"
        )

        file.write(
            "Quality Gate decision: NOT EVALUATED\n"
        )

        file.write(
            "Independent comparison: NOT PERFORMED\n"
        )

        file.write(
            "Registration approval: NOT GRANTED\n\n"
        )

        file.write(
            f"Validation rows: {len(validation_data)}\n\n"
        )

        for metric, value in metrics.items():

            if metric == "Model":
                file.write(f"{metric}: {value}\n")
            else:
                file.write(f"{metric}: {value:.6f}\n")

        file.write("\nConfusion matrix:\n")
        file.write(str(matrix))
        file.write("\n")

    # Create structured JSON evaluation report
    report = {
        "candidate_version": 3,
        "candidate_file": CANDIDATE_PATH.name,
        "candidate_sha256": candidate_hash,
        "model_integrity": "PASSED",
        "evaluation_dataset": VALIDATION_PATH.name,
        "evaluation_dataset_sha256": dataset_hash,
        "dataset_integrity": "PASSED",
        "evaluation_rows": len(validation_data),
        "metrics": {
            key: float(value)
            for key, value in metrics.items()
            if key != "Model"
        },
        "confusion_matrix": matrix.tolist(),
        "quality_gate_decision": "NOT_EVALUATED",
        "independent_comparison": False,
        "registration_approved": False,
    }

    # Save JSON report
    with JSON_REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\nCANDIDATE EVALUATION COMPLETED")

    print(f"TXT report saved to: {REPORT_PATH}")

    print(f"JSON report saved to: {JSON_REPORT_PATH}")

    print("Candidate is not registered in MLflow.")
    print("Quality Gate decision: NOT EVALUATED")
    print("Registration approval: NOT GRANTED")


if __name__ == "__main__":
    evaluate_candidate()
