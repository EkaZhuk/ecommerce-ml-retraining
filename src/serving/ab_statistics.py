
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

AB_LOG_PATH = (
    PROJECT_ROOT / "logs" / "ab_experiments.csv"
)

REPORT_PATH = (
    PROJECT_ROOT / "reports" / "ab_statistics.csv"
)


def calculate_ab_statistics(data):

    results = []

    grouped = data.groupby([
        "experiment_id",
        "ab_testing_enabled",
        "ab_group",
        "model_version",
        "model_stage",
    ])

    for keys, group in grouped:

        (
            experiment_id,
            ab_testing_enabled,
            ab_group,
            model_version,
            model_stage,
        ) = keys

        total = len(group)

        positive = int(
            group["prediction"].sum()
        )

        negative = total - positive

        results.append({
            "experiment_id": experiment_id,

            "ab_testing_enabled": ab_testing_enabled,

            "ab_group": ab_group,

            "model_version": model_version,

            "model_stage": model_stage,

            "total_predictions": total,

            "positive_predictions": positive,

            "negative_predictions": negative,

            "positive_prediction_rate": round(
                positive / total, 4
            ),

            "average_probability": round(
                group["purchase_probability"].mean(),
                4,
            ),

            "average_latency_ms": round(
                group["latency_ms"].mean(),
                3,
            ),

            "median_latency_ms": round(
                group["latency_ms"].median(),
                3,
            ),

            "p95_latency_ms": round(
                group["latency_ms"].quantile(0.95),
                3,
            ),

            "min_latency_ms": round(
                group["latency_ms"].min(),
                3,
            ),

            "max_latency_ms": round(
                group["latency_ms"].max(),
                3,
            ),
        })

    return pd.DataFrame(results)


def main():

    print("A/B EXPERIMENT STATISTICS")
    print("-" * 50)

    if not AB_LOG_PATH.exists():

        print("A/B experiment log does not exist.")

        return

    if AB_LOG_PATH.stat().st_size == 0:

        print("A/B experiment log is empty.")

        return

    data = pd.read_csv(
        AB_LOG_PATH,
        dtype={"model_version": str},
    )

    if data.empty:

        print("No A/B prediction records found.")

        return

    for column in [
        "prediction",
        "ab_testing_enabled",
    ]:

        data[column] = (
            data[column]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "true": True,
                "false": False,
            })
        )

        if data[column].isna().any():

            raise ValueError(
                f"Invalid boolean values in {column}."
            )

    print(f"Total log records: {len(data)}")

    statistics = calculate_ab_statistics(data)

    for _, row in statistics.iterrows():

        print("\n" + "-" * 50)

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

    print("\n" + "-" * 50)

    print(f"Report saved to: {REPORT_PATH}")

    if not data["ab_testing_enabled"].any():

        print("\nA/B testing is disabled.")

        print("Production-only statistics.")

        print("No active A/B experiment to compare.")

    print(
        "\nPositive prediction rate is not "
        "actual purchase conversion rate."
    )


if __name__ == "__main__":

    main()
