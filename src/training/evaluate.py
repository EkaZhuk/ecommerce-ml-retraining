
from pathlib import Path

import pandas as pd
from pycaret.classification import load_model, predict_model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODELS_PATH = PROJECT_ROOT / "models"
REPORTS_PATH = PROJECT_ROOT / "reports"

MODEL_VERSION = "version_2"
MODEL_PATH = MODELS_PATH / MODEL_VERSION
REPORT_PATH = REPORTS_PATH / f"{MODEL_VERSION}_evaluation.txt"


def evaluate_model():

    print("Loading test data...")

    test_data = pd.read_csv(TEST_PATH)

    print(f"Test rows: {len(test_data)}")

    print("\nLoading trained model...")

    model = load_model(str(MODEL_PATH))

    print(f"Model loaded: {MODEL_VERSION}")

    print("\nMaking predictions...")

    predictions = predict_model(
        model,
        data=test_data,
        raw_score=True,
    )

    print("\nPrediction columns:")
    print(predictions.columns.tolist())

    y_true = predictions["Revenue"]
    y_pred = predictions["prediction_label"]

    print("\nMODEL EVALUATION")

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=True,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=True,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=True,
        zero_division=0,
    )

    auc = roc_auc_score(
        y_true,
        predictions["prediction_score_1"],
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        zero_division=0,
    )

    print("\nClassification report:")
    print(report)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[False, True],
    )

    print("Confusion matrix:")
    print(matrix)

    REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        file.write("MODEL EVALUATION REPORT\n\n")
        file.write(f"Model version: {MODEL_VERSION}\n")
        file.write(f"Test rows: {len(test_data)}\n\n")

        file.write(f"Accuracy:  {accuracy:.4f}\n")
        file.write(f"Precision: {precision:.4f}\n")
        file.write(f"Recall:    {recall:.4f}\n")
        file.write(f"F1-score:  {f1:.4f}\n")
        file.write(f"ROC-AUC:   {auc:.4f}\n")

        file.write("\nClassification report:\n")
        file.write(report)

        file.write("\nConfusion matrix:\n")
        file.write(str(matrix))

    print(f"\nReport saved to: {REPORT_PATH}")

    print("\nEVALUATION COMPLETED!")


if __name__ == "__main__":
    evaluate_model()
