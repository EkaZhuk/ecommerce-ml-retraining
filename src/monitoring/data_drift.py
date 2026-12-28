
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
CURRENT_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "drift_report.csv"

THRESHOLD = 0.2
EPSILON = 0.0001


def calculate_psi(expected, actual):
    """Calculate PSI between reference and current distributions."""

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    expected = np.clip(expected, EPSILON, None)
    actual = np.clip(actual, EPSILON, None)

    return np.sum(
        (actual - expected) * np.log(actual / expected)
    )


def numeric_psi(reference, current):
    """Calculate PSI for a numerical feature."""
    if pd.api.types.is_bool_dtype(reference):
        return categorical_psi(reference, current)
    bins = np.unique(
        np.quantile(reference.dropna(), np.linspace(0, 1, 11))
    )

    if len(bins) < 2:
        return 0.0

    bins[0] = -np.inf
    bins[-1] = np.inf

    reference_bins = pd.cut(reference, bins=bins)
    current_bins = pd.cut(current, bins=bins)

    categories = reference_bins.cat.categories

    expected = (
        reference_bins.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    actual = (
        current_bins.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    return calculate_psi(expected, actual)


def categorical_psi(reference, current):
    """Calculate PSI for a categorical feature."""

    reference = reference.fillna("__MISSING__").astype(str)
    current = current.fillna("__MISSING__").astype(str)

    categories = sorted(set(reference) | set(current))

    expected = (
        reference.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    actual = (
        current.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    return calculate_psi(expected, actual)


def run_drift_monitoring():
    print("Loading datasets...")

    train = pd.read_csv(TRAIN_PATH)
    current = pd.read_csv(CURRENT_PATH)

    print(f"Reference rows: {len(train)}")
    print(f"Current rows: {len(current)}")

    # Revenue — целевая переменная, не анализируем её как признак
    features = [
        column for column in train.columns
        if column != "Revenue"
    ]

    results = []

    print("\nCalculating PSI...\n")

    for column in features:
        if pd.api.types.is_numeric_dtype(train[column]):
            psi = numeric_psi(train[column], current[column])
        else:
            psi = categorical_psi(train[column], current[column])

        if psi < 0.1:
            status = "Stable"
        elif psi < THRESHOLD:
            status = "Moderate drift"
        else:
            status = "Significant drift"

        results.append({
            "feature": column,
            "psi": psi,
            "status": status,
        })

        print(f"{column}: PSI={psi:.4f} — {status}")

    report = pd.DataFrame(results)
    report = report.sort_values("psi", ascending=False)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT_PATH, index=False)

    print("\nDRIFT MONITORING SUMMARY")

    significant = report[report["psi"] >= THRESHOLD]

    if not significant.empty:
        print("WARNING: Significant data drift detected!")
        print(significant.to_string(index=False))
    else:
        print("No significant data drift detected.")

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    run_drift_monitoring()
