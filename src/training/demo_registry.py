from pathlib import Path

import json
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature

from pycaret.classification import (
    setup,
    create_model,
    save_model,
    load_model,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from quality_gate import quality_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed_v2"

DEMO_PATH = (
    PROJECT_ROOT / "airflow_workspace" / "demo_registry"
)

MODEL_NAME = "ecommerce_demo_classifier"


def evaluate(model, data):

    X = data.drop(columns=["Revenue"])
    y = data["Revenue"]

    predictions = model.predict(X)

    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(X)[:, positive_index]

    return {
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
    }


def register_model(model, metrics, model_type, stage, X):

    with mlflow.start_run(run_name=model_type) as run:

        mlflow.log_params({
            "model_type": model_type,
            "mode": "DEMONSTRATION",
            "evaluation_dataset": "validation.csv",
        })

        mlflow.log_metrics(metrics)

        signature = infer_signature(
            X,
            model.predict(X),
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X.head(3),
        )

        model_uri = f"runs:/{run.info.run_id}/model"

        registered = mlflow.register_model(
            model_uri,
            MODEL_NAME,
        )

    client = MlflowClient()

    client.set_model_version_tag(
        MODEL_NAME,
        registered.version,
        "mode",
        "DEMONSTRATION",
    )

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=registered.version,
        stage=stage,
        archive_existing_versions=False,
    )

    print(f"Registered version: {registered.version}")
    print(f"Stage: {stage}")

    return str(registered.version)


def main():

    if DEMO_PATH.exists():
        raise RuntimeError(
            "Demo registry already exists. "
            "Existing registry will not be overwritten."
        )

    DEMO_PATH.mkdir(parents=True)

    mlflow.set_tracking_uri(
        (DEMO_PATH / "mlruns").as_uri()
    )

    mlflow.set_registry_uri(
        (DEMO_PATH / "mlruns").as_uri()
    )

    mlflow.set_experiment("ecommerce_demo_experiment")

    train_data = pd.read_csv(DATA_PATH / "train.csv")

    validation_data = pd.read_csv(
        DATA_PATH / "validation.csv"
    )

    X = validation_data.drop(columns=["Revenue"])

    print("DEMONSTRATION MODEL REGISTRY")
    print("-" * 60)

    setup(
        data=train_data,
        test_data=validation_data,
        target="Revenue",
        session_id=42,
        index=False,
        fold=5,
        n_jobs=1,
        fix_imbalance=True,
        log_experiment=False,
        verbose=False,
    )

    baseline = create_model("lr", verbose=False)

    candidate = create_model("gbc", verbose=False)

    save_model(
        baseline,
        str(DEMO_PATH / "baseline"),
        verbose=False,
    )

    save_model(
        candidate,
        str(DEMO_PATH / "candidate"),
        verbose=False,
    )

    baseline_pipeline = load_model(
        str(DEMO_PATH / "baseline"),
        verbose=False,
    )

    candidate_pipeline = load_model(
        str(DEMO_PATH / "candidate"),
        verbose=False,
    )

    baseline_metrics = evaluate(
        baseline_pipeline,
        validation_data,
    )

    candidate_metrics = evaluate(
        candidate_pipeline,
        validation_data,
    )

    comparison = pd.DataFrame(
        [baseline_metrics, candidate_metrics],
        index=["Logistic Regression", "Gradient Boosting"],
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string())

    decision = quality_gate(
        baseline_metrics,
        candidate_metrics,
    )

    production_version = register_model(
        baseline_pipeline,
        baseline_metrics,
        "Logistic Regression",
        "Production",
        X,
    )

    staging_version = None

    if decision == "ACCEPT":

        staging_version = register_model(
            candidate_pipeline,
            candidate_metrics,
            "Gradient Boosting",
            "Staging",
            X,
        )

    report = {
        "mode": "DEMONSTRATION",
        "model_name": MODEL_NAME,
        "production_version": production_version,
        "staging_version": staging_version,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "quality_gate_decision": decision,
        "evaluation_rows": len(validation_data),
        "real_production_changed": False,
    }

    with (DEMO_PATH / "registry_report.json").open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    comparison.to_csv(
        DEMO_PATH / "model_comparison.csv"
    )

    print("\nDEMO REGISTRY COMPLETED")
    print(f"Production version: {production_version}")
    print(f"Staging version: {staging_version}")
    print(f"Quality Gate: {decision}")
    print("Real Production remains unchanged.")


if __name__ == "__main__":

    main()
