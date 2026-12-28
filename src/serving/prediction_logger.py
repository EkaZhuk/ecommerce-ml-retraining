
from pathlib import Path
from datetime import datetime, timezone
from threading import Lock
import csv
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOGS_PATH = PROJECT_ROOT / "logs"

PREDICTIONS_PATH = LOGS_PATH / "predictions.csv"

LOG_LOCK = Lock()


FIELDS = [
    "request_id",
    "timestamp",
    "model_name",
    "model_version",
    "model_stage",
    "prediction",
    "purchase_probability",
    "latency_ms",
]


def log_prediction(
    model_name,
    model_version,
    model_stage,
    prediction,
    purchase_probability,
    latency_ms,
):

    request_id = str(uuid.uuid4())

    record = {
        "request_id": request_id,

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "model_name": model_name,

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
            not PREDICTIONS_PATH.exists()
            or PREDICTIONS_PATH.stat().st_size == 0
        )

        with PREDICTIONS_PATH.open(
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
