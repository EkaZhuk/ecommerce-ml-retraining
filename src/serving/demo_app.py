from pathlib import Path
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from uuid import uuid4
import math
import json

import pandas as pd

from flask import Flask, jsonify, request

from validation import validate_input
from ab_router import select_model
from demo_model_loader import load_demo_models


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_PATH = (
    PROJECT_ROOT
    / "airflow_workspace"
    / "demo_registry"
    / "ab_requests.jsonl"
)

app = Flask(__name__)

MODELS = load_demo_models()

EXPERIMENT_ID = "ecommerce_demo_ab_v1"

CONFIG = {
    "enabled": True,
    "candidate_ratio": 0.10,
    "revision": 1,
}

CONFIG_LOCK = Lock()
LOG_LOCK = Lock()

FEATURES = [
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
]


def get_config():

    with CONFIG_LOCK:
        return CONFIG.copy()


def write_log(record):

    with LOG_LOCK:

        with LOG_PATH.open(
            "a", encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=True,
                    allow_nan=False,
                ) + "\n"
            )


@app.get("/health")
def health():

    return jsonify({
        "status": "healthy",
        "mode": "DEMONSTRATION",
        "models_loaded": len(MODELS),
        "production_version": MODELS["A"]["model_version"],
        "staging_version": MODELS["B"]["model_version"],
    })


@app.get("/ab/status")
def ab_status():

    config = get_config()

    ratio = (
        config["candidate_ratio"]
        if config["enabled"]
        else 0.0
    )

    return jsonify({
        "experiment_id": EXPERIMENT_ID,
        "enabled": config["enabled"],
        "candidate_ratio": config["candidate_ratio"],
        "config_revision": config["revision"],
        "effective_traffic_a": 1.0 - ratio,
        "effective_traffic_b": ratio,
        "production_version": MODELS["A"]["model_version"],
        "staging_version": MODELS["B"]["model_version"],
    })


@app.post("/ab/config")
def update_config():

    data = request.get_json(silent=True)

    if not isinstance(data, dict) or not data:
        return jsonify({"error": "JSON object required"}), 400

    if set(data) - {"enabled", "candidate_ratio"}:
        return jsonify({"error": "Unknown config field"}), 400

    if "enabled" in data:

        if type(data["enabled"]) is not bool:
            return jsonify({"error": "enabled must be boolean"}), 400

    if "candidate_ratio" in data:

        ratio = data["candidate_ratio"]

        if type(ratio) not in (int, float) or not 0 <= ratio <= 1:
            return jsonify({"error": "Ratio must be between 0 and 1"}), 400

    with CONFIG_LOCK:

        CONFIG.update(data)
        CONFIG["revision"] += 1

    return ab_status()


@app.post("/predict")
def predict():

    started = perf_counter()

    request_id = str(uuid4())

    record = {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment_id": EXPERIMENT_ID,
        "mode": "DEMONSTRATION",
    }

    data = request.get_json(silent=True)

    visitor_id = request.headers.get("X-Visitor-ID", "").strip()

    errors = validate_input(data)

    if not visitor_id or len(visitor_id) > 128:
        errors["visitor_id"] = "Valid X-Visitor-ID header required"

    if errors:

        record.update({
            "status": "INVALID_REQUEST",
            "http_status": 400,
            "errors": errors,
        })

        write_log(record)

        return jsonify({
            "request_id": request_id,
            "errors": errors,
        }), 400

    config = get_config()

    group = select_model(
        assignment_id=visitor_id,
        candidate_available=config["enabled"],
        candidate_ratio=config["candidate_ratio"],
    )

    selected = MODELS[group]

    record.update({
        "visitor_id": visitor_id,
        "ab_group": group,
        "ab_testing_enabled": config["enabled"],
        "candidate_ratio": config["candidate_ratio"],
        "config_revision": config["revision"],
        "model_name": selected["model_name"],
        "model_version": selected["model_version"],
        "model_stage": selected["model_stage"],
        "features": data,
    })

    try:

        X = pd.DataFrame(
            [data],
            columns=FEATURES,
        )

        model = selected["model"]

        prediction = bool(model.predict(X)[0])

        positive_index = list(model.classes_).index(1)

        probability = float(
            model.predict_proba(X)[0, positive_index]
        )

        if not math.isfinite(probability):
            raise ValueError("Invalid model probability")

    except Exception:

        record.update({
            "status": "PREDICTION_FAILED",
            "http_status": 500,
            "latency_ms": round(
                (perf_counter() - started) * 1000, 3
            ),
        })

        write_log(record)

        app.logger.exception("Prediction failed")

        return jsonify({
            "request_id": request_id,
            "error": "Prediction failed",
        }), 500

    record.update({
        "status": "SUCCESS",
        "http_status": 200,
        "prediction": prediction,
        "purchase_probability": probability,
        "latency_ms": round(
            (perf_counter() - started) * 1000, 3
        ),
    })

    try:
        write_log(record)

    except Exception:

        app.logger.exception("Logging failed")

        return jsonify({
            "request_id": request_id,
            "error": "Prediction logging failed",
        }), 503

    return jsonify({
        key: value
        for key, value in record.items()
        if key != "features"
    })


if __name__ == "__main__":

    print("DEMONSTRATION A/B API")
    print("Production A: 90%")
    print("Staging B: 10%")

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False,
    )
