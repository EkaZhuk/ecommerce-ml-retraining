
from pathlib import Path
from datetime import datetime, timezone
from threading import Lock

import csv


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOGS_PATH = PROJECT_ROOT / "logs"

AB_LOG_PATH = LOGS_PATH / "ab_experiments.csv"

LOG_LOCK = Lock()


FIELDS = [
    "request_id",
    "timestamp",
    "experiment_id",
    "ab_group",
    "ab_testing_enabled",
    "model_version",
    "model_stage",
    "prediction",
    "purchase_probability",
    "latency_ms",
]


def log_ab_prediction(
    request_id,
    experiment_id,
    ab_group,
    ab_testing_enabled,
    model_version,
    model_stage,
    prediction,
    purchase_probability,
    latency_ms,
):

    if not isinstance(request_id, str) or not request_id.strip():

        raise ValueError(
            "Request ID is required."
        )

    if ab_group not in ("A", "B"):

        raise ValueError(
            "A/B group must be A or B."
        )

    if type(ab_testing_enabled) is not bool:

        raise ValueError(
            "A/B testing status must be boolean."
        )

    if not ab_testing_enabled and ab_group == "B":

        raise ValueError(
            "Group B is not allowed when A/B testing is disabled."
        )

    record = {
        "request_id": request_id,

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "experiment_id": experiment_id,

        "ab_group": ab_group,

        "ab_testing_enabled": ab_testing_enabled,

        "model_version": str(model_version),

        "model_stage": model_stage,

        "prediction": bool(prediction),

        "purchase_probability": float(
            purchase_probability
        ),

        "latency_ms": round(
            float(latency_ms), 3
        ),
    }

    LOGS_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    with LOG_LOCK:

        write_header = (
            not AB_LOG_PATH.exists()
            or AB_LOG_PATH.stat().st_size == 0
        )

        with AB_LOG_PATH.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=FIELDS,
            )

            if write_header:

                writer.writeheader()

            writer.writerow(record)

    return request_id
