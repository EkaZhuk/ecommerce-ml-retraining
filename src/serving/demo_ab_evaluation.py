from pathlib import Path
import json

import pandas as pd
import numpy as np

from scipy.stats import binomtest

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from demo_model_loader import load_demo_models


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed_v2" / "test.csv"
)

REPORT_PATH = (
    PROJECT_ROOT / "airflow_workspace" / "demo_registry"
)

ALPHA = 0.05


def evaluate(model, X, y):

    predictions = np.asarray(model.predict(X))

    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(X)[:, positive_index]

    metrics = {
        "Accuracy": float(accuracy_score(y, predictions)),
        "Precision": float(precision_score(
            y, predictions, zero_division=0
        )),
        "Recall": float(recall_score(
            y, predictions, zero_division=0
        )),
        "F1-score": float(f1_score(
            y, predictions, zero_division=0
        )),
        "ROC-AUC": float(roc_auc_score(y, probabilities)),
        "Positive prediction rate": float(
            np.mean(predictions == 1)
        ),
        "Average purchase probability": float(
            np.mean(probabilities)
        ),
    }

    matrix = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).tolist()

    return metrics, predictions, probabilities, matrix


def main():

    print("DEMONSTRATION A/B STATISTICAL EVALUATION")
    print("=" * 60)

    models = load_demo_models()

    data = pd.read_csv(DATA_PATH)

    X = data.drop(columns=["Revenue"])

    y = data["Revenue"].to_numpy()

    metrics_a, pred_a, prob_a, matrix_a = evaluate(
        models["A"]["model"], X, y
    )

    metrics_b, pred_b, prob_b, matrix_b = evaluate(
        models["B"]["model"], X, y
    )

    comparison = pd.DataFrame(
        [metrics_a, metrics_b],
        index=["A - Production", "B - Staging"],
    )

    print(f"\nEvaluation rows: {len(data)}")

    print("\nMODEL METRICS")
    print(comparison.to_string())

    print("\nProduction confusion matrix:")
    print(np.array(matrix_a))

    print("\nStaging confusion matrix:")
    print(np.array(matrix_b))

    correct_a = pred_a == y
    correct_b = pred_b == y

    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))

    discordant = a_only + b_only

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(
                a_only,
                discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    significant = p_value < ALPHA

    print("\nEXACT MCNEMAR TEST")
    print("-" * 60)
    print(f"Only A correct: {a_only}")
    print(f"Only B correct: {b_only}")
    print(f"Alpha: {ALPHA}")
    print(f"P-value: {p_value:.10g}")
    print(f"Statistically significant: {significant}")

    if (
        significant
        and metrics_b["Accuracy"] > metrics_a["Accuracy"]
        and metrics_b["ROC-AUC"] >= metrics_a["ROC-AUC"]
        and metrics_b["F1-score"] >= metrics_a["F1-score"]
    ):
        decision = "RECOMMEND_FURTHER_AB_TESTING"
    else:
        decision = "KEEP_BASELINE"

    actual_conversion = float(np.mean(y == 1))

    print("\nBUSINESS METRICS")
    print("-" * 60)
    print(f"Observed dataset conversion: {actual_conversion:.2%}")
    print(
        "A positive prediction rate: "
        f"{metrics_a['Positive prediction rate']:.2%}"
    )
    print(
        "B positive prediction rate: "
        f"{metrics_b['Positive prediction rate']:.2%}"
    )
    print("Actual experimental conversion uplift: NOT AVAILABLE")

    report = {
        "mode": "OFFLINE_DEMONSTRATION",
        "evaluation_dataset": "test.csv",
        "evaluation_rows": len(data),
        "model_a_version": models["A"]["model_version"],
        "model_b_version": models["B"]["model_version"],
        "metrics_a": metrics_a,
        "metrics_b": metrics_b,
        "confusion_matrix_a": matrix_a,
        "confusion_matrix_b": matrix_b,
        "statistical_test": "Exact McNemar",
        "alpha": ALPHA,
        "only_a_correct": a_only,
        "only_b_correct": b_only,
        "p_value": p_value,
        "statistically_significant": significant,
        "observed_dataset_conversion": actual_conversion,
        "actual_conversion_uplift": None,
        "decision": decision,
        "promotion_approved": False,
        "real_production_changed": False,
    }

    comparison.to_csv(
        REPORT_PATH / "ab_model_metrics.csv"
    )

    predictions = pd.DataFrame({
        "actual_revenue": y,
        "prediction_a": pred_a,
        "prediction_b": pred_b,
        "probability_a": prob_a,
        "probability_b": prob_b,
        "correct_a": correct_a,
        "correct_b": correct_b,
    })

    predictions.to_csv(
        REPORT_PATH / "ab_offline_predictions.csv",
        index=False,
    )

    with (REPORT_PATH / "ab_evaluation_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nFINAL DECISION")
    print(decision)
    print("Automatic promotion: DISABLED")
    print("Real Production remains unchanged.")

    print("\nA/B EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
