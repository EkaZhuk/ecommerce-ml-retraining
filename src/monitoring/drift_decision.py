from pathlib import Path

import numpy as np
import pandas as pd

from data_drift import THRESHOLD


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_PATH = PROJECT_ROOT / "reports" / "drift_report.csv"

EXPECTED_FEATURES = {
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
}


def make_drift_decision(report_path=REPORT_PATH):

    report_path = Path(report_path)

    if not report_path.is_file():
        raise FileNotFoundError(
            f"Drift report not found: {report_path}"
        )

    report = pd.read_csv(report_path)

    required_columns = {"feature", "psi", "status"}

    if not required_columns.issubset(report.columns):
        raise ValueError("Invalid drift report columns.")

    if report.empty:
        raise ValueError("Drift report is empty.")

    if report["feature"].duplicated().any():
        raise ValueError("Duplicate features in drift report.")

    if set(report["feature"]) != EXPECTED_FEATURES:
        raise ValueError("Unexpected or missing features.")

    report["psi"] = pd.to_numeric(
        report["psi"],
        errors="raise",
    )

    if not np.isfinite(report["psi"]).all():
        raise ValueError("Invalid PSI values.")

    if (report["psi"] < 0).any():
        raise ValueError("PSI cannot be negative.")

    max_psi = float(report["psi"].max())

    significant = report[
        report["psi"] >= THRESHOLD
    ]

    significant_features = significant[
        "feature"
    ].tolist()

    decision = (
        "RETRAIN"
        if significant_features
        else "SKIP_RETRAINING"
    )

    print("DRIFT DECISION")
    print("-" * 50)
    print(f"Total features: {len(report)}")
    print(f"Maximum PSI: {max_psi:.4f}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Significant features: {len(significant_features)}")

    if significant_features:
        print("Drifted features:")
        for feature in significant_features:
            print(f"  - {feature}")

    print(f"Decision: {decision}")

    return {
        "decision": decision,
        "max_psi": max_psi,
        "threshold": THRESHOLD,
        "total_features": len(report),
        "significant_features": significant_features,
    }


if __name__ == "__main__":
    make_drift_decision()
