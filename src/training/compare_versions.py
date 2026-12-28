from pathlib import Path

import pandas as pd

from pycaret.classification import load_model, predict_model
from quality_gate import quality_gate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODELS_PATH = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_comparison.txt"


def evaluate_version(model_name, model_path, test_data):

    print(f"\nEvaluating {model_name}...")

    model = load_model(str(model_path))

    predictions = predict_model(
        model,
        data=test_data,
        raw_score=True,
    )

    y_true = predictions["Revenue"]
    y_pred = predictions["prediction_label"]

    score_column = "prediction_score_1"

    if score_column not in predictions.columns:
        raise ValueError(
            f"Column {score_column} not found. "
            f"Available columns: {predictions.columns.tolist()}"
        )

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, pos_label=True, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, pos_label=True, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred, pos_label=True, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_true, predictions[score_column]
        ),
    }

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[False, True],
    )

    print(f"\n{model_name} metrics:")

    for metric, value in metrics.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("Confusion matrix:")
    print(matrix)

    return metrics, matrix


def compare_versions():

    print("Loading test data...")

    test_data = pd.read_csv(TEST_PATH)

    print(f"Test rows: {len(test_data)}")

    metrics_v1, matrix_v1 = evaluate_version(
        "Version 1",
        MODELS_PATH / "version_1",
        test_data,
    )

    metrics_v2, matrix_v2 = evaluate_version(
        "Version 2",
        MODELS_PATH / "version_2",
        test_data,
    )

    results = pd.DataFrame([
        metrics_v1,
        metrics_v2,
    ])

    print("\nMODEL COMPARISON")
    print(results.to_string(index=False))

    if metrics_v2["ROC-AUC"] > metrics_v1["ROC-AUC"]:
        winner = "Version 2"
    elif metrics_v2["ROC-AUC"] < metrics_v1["ROC-AUC"]:
        winner = "Version 1"
    else:
        winner = "Tie"

    print(f"\nBest model by ROC-AUC: {winner}")

    production_metrics = {
        "ROC-AUC": metrics_v1["ROC-AUC"],
        "F1-score": metrics_v1["F1-score"],
    }

    candidate_metrics = {
        "ROC-AUC": metrics_v2["ROC-AUC"],
        "F1-score": metrics_v2["F1-score"],
    }

    decision = quality_gate(
        production_metrics,
        candidate_metrics,
    )

    print(f"\nQuality Gate decision: {decision}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        file.write("MODEL VERSION COMPARISON\n\n")

        file.write(f"Test rows: {len(test_data)}\n\n")

        file.write(results.to_string(index=False))

        file.write("\n\nVersion 1 confusion matrix:\n")
        file.write(str(matrix_v1))

        file.write("\n\nVersion 2 confusion matrix:\n")
        file.write(str(matrix_v2))

        file.write(f"\n\nBest model by ROC-AUC: {winner}\n")

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    compare_versions()