import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "final"

METRICS_PATH = REPORT_DIR / "ab_model_metrics.csv"
EVALUATION_PATH = REPORT_DIR / "ab_evaluation_report.json"

METRICS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]

COLOR_A = "#4477AA"
COLOR_B = "#228833"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_figure(fig, filename):
    path = REPORT_DIR / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {filename}")


def plot_metrics(metrics):
    x = np.arange(len(METRICS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    bars_a = ax.bar(
        x - width / 2,
        metrics.iloc[0][METRICS].astype(float),
        width,
        label="A - Logistic Regression",
        color=COLOR_A,
    )

    bars_b = ax.bar(
        x + width / 2,
        metrics.iloc[1][METRICS].astype(float),
        width,
        label="B - Gradient Boosting",
        color=COLOR_B,
    )

    ax.bar_label(bars_a, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(bars_b, fmt="%.3f", padding=3, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(METRICS)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Metric value")
    ax.set_title("Offline Model Performance Comparison")
    ax.legend(loc="lower center")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()
    save_figure(fig, "ab_metrics.png")


def plot_confusion_matrices(report):
    matrices = [
        np.array(report["confusion_matrix_a"]),
        np.array(report["confusion_matrix_b"]),
    ]

    titles = [
        "A - Logistic Regression",
        "B - Gradient Boosting",
    ]

    vmax = max(matrix.max() for matrix in matrices)

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5),
        constrained_layout=True,
    )

    for ax, matrix, title in zip(axes, matrices, titles):
        image = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=vmax,
        )

        for i in range(2):
            for j in range(2):
                value = matrix[i, j]
                ax.text(
                    j, i, str(value),
                    ha="center",
                    va="center",
                    fontsize=16,
                    color="white" if value > vmax / 2 else "black",
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["False", "True"])
        ax.set_yticklabels(["False", "True"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(title)

    fig.colorbar(image, ax=axes, shrink=0.8)
    fig.suptitle("Confusion Matrices - Offline Evaluation")

    save_figure(fig, "ab_confusion_matrices.png")


def plot_traffic():
    # Observed counts from the completed API smoke test.
    labels = ["90/10", "50/50", "A/B disabled"]

    counts_a = np.array([89, 44, 10])
    counts_b = np.array([11, 56, 0])

    totals = counts_a + counts_b

    share_a = counts_a / totals * 100
    share_b = counts_b / totals * 100

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(labels, share_a, color=COLOR_A, label="Group A")
    ax.barh(
        labels, share_b,
        left=share_a,
        color=COLOR_B,
        label="Group B",
    )

    for i, (a, b) in enumerate(zip(share_a, share_b)):
        ax.text(
            a / 2, i, f"{a:.0f}%",
            ha="center", va="center", color="white",
        )

        if b > 0:
            ax.text(
                a + b / 2, i, f"{b:.0f}%",
                ha="center", va="center", color="white",
            )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of requests (%)")
    ax.set_title("Observed API Traffic Distribution")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    fig.tight_layout()
    save_figure(fig, "ab_traffic_distribution.png")


def plot_metric_changes(metrics):
    changes = (
        metrics.iloc[1][METRICS].astype(float)
        - metrics.iloc[0][METRICS].astype(float)
    ) * 100

    colors = [
        COLOR_B if value >= 0 else "#CC6677"
        for value in changes
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(METRICS, changes, color=colors)

    ax.bar_label(
        bars,
        labels=[f"{value:+.2f}" for value in changes],
        padding=5,
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(min(changes) - 3, max(changes) + 3)
    ax.set_xlabel("Change in percentage points")
    ax.set_title("Model B Performance Change Relative to Model A")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()
    save_figure(fig, "ab_metric_changes.png")


def main():
    metrics = pd.read_csv(METRICS_PATH, index_col=0)

    with EVALUATION_PATH.open(encoding="utf-8") as file:
        report = json.load(file)

    expected_rows = ["A - Production", "B - Staging"]

    if metrics.index.tolist() != expected_rows:
        raise ValueError("Unexpected model order")

    for metric in METRICS:
        if not np.isclose(
            metrics.iloc[0][metric],
            report["metrics_a"][metric],
        ):
            raise ValueError(f"Model A metric mismatch: {metric}")

        if not np.isclose(
            metrics.iloc[1][metric],
            report["metrics_b"][metric],
        ):
            raise ValueError(f"Model B metric mismatch: {metric}")

    print("AB RESULTS VISUALIZATION")
    print("-" * 50)

    plot_metrics(metrics)
    plot_confusion_matrices(report)
    plot_traffic()
    plot_metric_changes(metrics)

    print("-" * 50)
    print("All four charts generated successfully.")


if __name__ == "__main__":
    main()
