
from pathlib import Path
from time import perf_counter
import uuid

import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from flask import Flask, jsonify, request

from validation import validate_input
from prediction_logger import log_prediction
from ab_router import select_model
from ab_logger import log_ab_prediction


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLRUNS_PATH = PROJECT_ROOT / "mlruns"

MODEL_NAME = "ecommerce_purchase_classifier"


AB_TESTING_ENABLED = False

CANDIDATE_AVAILABLE = False

CANDIDATE_RATIO = 0.10

EXPERIMENT_ID = "production_only"


mlflow.set_tracking_uri(
    MLRUNS_PATH.as_uri()
)

app = Flask(__name__)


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


def load_production_model():

    print("Loading Production model from MLflow...")

    client = MlflowClient()

    versions = client.get_latest_versions(
        MODEL_NAME,
        stages=["Production"],
    )

    if len(versions) != 1:

        raise RuntimeError(
            "Expected exactly one Production model."
        )

    model_version = versions[0].version

    model_uri = (
        f"models:/{MODEL_NAME}/{model_version}"
    )

    model = mlflow.sklearn.load_model(
        model_uri
    )

    print("Production model loaded successfully.")
    print(f"Model name: {MODEL_NAME}")
    print(f"Model version: {model_version}")

    return model, model_version


model, model_version = load_production_model()


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "model_name": MODEL_NAME,
        "model_version": model_version,
        "model_stage": "Production",
        "ab_testing_enabled": AB_TESTING_ENABLED,
        "candidate_available": CANDIDATE_AVAILABLE,
    })


@app.route("/ab/status", methods=["GET"])
def ab_status():

    return jsonify({
        "experiment_id": EXPERIMENT_ID,
        "ab_testing_enabled": AB_TESTING_ENABLED,
        "candidate_available": CANDIDATE_AVAILABLE,
        "configured_candidate_ratio": CANDIDATE_RATIO,
        "effective_production_ratio": 1.0,
        "effective_candidate_ratio": 0.0,
        "production_version": model_version,
        "candidate_version": None,
        "mode": "production_only",
    })


@app.route("/predict", methods=["POST"])
def predict():

    start_time = perf_counter()

    data = request.get_json(silent=True)

    validation_errors = validate_input(data)

    if validation_errors:

        return jsonify({
            "error": "Input validation failed.",
            "details": validation_errors,
        }), 400

    assignment_id = request.headers.get(
        "X-Visitor-ID", ""
    ).strip()

    if not assignment_id:

        assignment_id = str(uuid.uuid4())

    ab_group = select_model(
        assignment_id=assignment_id,
        candidate_available=(
            AB_TESTING_ENABLED
            and CANDIDATE_AVAILABLE
        ),
        candidate_ratio=CANDIDATE_RATIO,
    )

    if ab_group != "A":

        app.logger.error(
            "Candidate routing is not implemented."
        )

        return jsonify({
            "error": "Candidate model is unavailable."
        }), 503

    try:

        input_data = pd.DataFrame(
            [data],
            columns=FEATURES,
        )

        prediction = bool(
            model.predict(input_data)[0]
        )

        probabilities = model.predict_proba(
            input_data
        )[0]

        positive_index = list(
            model.classes_
        ).index(1)

        purchase_probability = float(
            probabilities[positive_index]
        )

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

    except Exception:

        app.logger.exception("Prediction failed.")

        return jsonify({
            "error": "Prediction failed."
        }), 500

    request_id = None

    logging_status = "success"

    ab_logging_status = "skipped"

    try:

        request_id = log_prediction(
            model_name=MODEL_NAME,
            model_version=model_version,
            model_stage="Production",
            prediction=prediction,
            purchase_probability=purchase_probability,
            latency_ms=latency_ms,
        )

    except Exception:

        logging_status = "failed"

        app.logger.exception(
            "Prediction logging failed."
        )

    if request_id is not None:

        try:

            log_ab_prediction(
                request_id=request_id,
                experiment_id=EXPERIMENT_ID,
                ab_group=ab_group,
                ab_testing_enabled=AB_TESTING_ENABLED,
                model_version=model_version,
                model_stage="Production",
                prediction=prediction,
                purchase_probability=purchase_probability,
                latency_ms=latency_ms,
            )

            ab_logging_status = "success"

        except Exception:

            ab_logging_status = "failed"

            app.logger.exception(
                "A/B prediction logging failed."
            )

    return jsonify({
        "request_id": request_id,
        "prediction": prediction,
        "purchase_probability": purchase_probability,
        "model_name": MODEL_NAME,
        "model_version": model_version,
        "model_stage": "Production",
        "latency_ms": round(latency_ms, 3),
        "logging_status": logging_status,
        "ab_group": ab_group,
        "ab_testing_enabled": AB_TESTING_ENABLED,
        "experiment_id": EXPERIMENT_ID,
        "ab_logging_status": ab_logging_status,
    })


if __name__ == "__main__":

    print("A/B Testing enabled:", AB_TESTING_ENABLED)

    print("Candidate available:", CANDIDATE_AVAILABLE)

    print("Configured candidate ratio:", CANDIDATE_RATIO)

    print("Experiment ID:", EXPERIMENT_ID)

    print("Routing mode: Production only")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )
