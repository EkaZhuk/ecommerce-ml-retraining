
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = (
    PROJECT_ROOT / "logs" / "predictions.csv"
)

REPORT_PATH = (
    PROJECT_ROOT / "reports" / "prediction_statistics.csv"
)


def calculate_statistics(data):

    results = []

    grouped = data.groupby([
        "model_name",
        "model_version",
        "model_stage",
    ])

    for (name, version, stage), group in grouped:

        total = len(group)

        positive = int(
            group["prediction"].sum()
        )

        negative = total - positive

        results.append({
            "model_name": name,
            "model_version": version,
            "model_stage": stage,

            "total_predictions": total,

            "positive_predictions": positive,

            "negative_predictions": negative,

            "positive_prediction_rate": round(
                positive / total, 4
            ),

            "average_probability": round(
                group["purchase_probability"].mean(), 4
            ),

            "average_latency_ms": round(
                group["latency_ms"].mean(), 3
            ),

            "median_latency_ms": round(
                group["latency_ms"].median(), 3
            ),

            "p95_latency_ms": round(
                group["latency_ms"].quantile(0.95), 3
            ),

            "min_latency_ms": round(
                group["latency_ms"].min(), 3
            ),

            "max_latency_ms": round(
                group["latency_ms"].max(), 3
            ),
        })

    return pd.DataFrame(results)


def main():

    print("PREDICTION STATISTICS")
    print("=" * 60)

    if not PREDICTIONS_PATH.exists():

        print("Prediction log does not exist.")
        return

    try:

        data = pd.read_csv(
            PREDICTIONS_PATH,
            dtype={"model_version": str},
        )

    except pd.errors.EmptyDataError:

        print("Prediction log is empty.")
        return

    if data.empty:

        print("No predictions available.")
        return

    data["prediction"] = (
        data["prediction"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
        })
    )

    if data["prediction"].isna().any():

        raise ValueError(
            "Invalid prediction values in log."
        )

    statistics = calculate_statistics(data)

    print(f"Total log records: {len(data)}")

    print()

    for _, row in statistics.iterrows():

        print("-" * 60)

        for column, value in row.items():

            print(f"{column}: {value}")

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    statistics.to_csv(
        REPORT_PATH,
        index=False,
    )

    print("-" * 60)
    print("Statistics successfully calculated.")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":

    main()
