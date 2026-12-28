from pathlib import Path

import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGISTRY_PATH = (
    PROJECT_ROOT
    / "airflow_workspace"
    / "demo_registry"
    / "mlruns"
)

MODEL_NAME = "ecommerce_demo_classifier"


def load_demo_models():

    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(REGISTRY_PATH)

    mlflow.set_tracking_uri(REGISTRY_PATH.as_uri())
    mlflow.set_registry_uri(REGISTRY_PATH.as_uri())

    client = MlflowClient()

    models = {}

    for group, stage in [
        ("A", "Production"),
        ("B", "Staging"),
    ]:

        versions = client.get_latest_versions(
            MODEL_NAME,
            stages=[stage],
        )

        if len(versions) != 1:
            raise RuntimeError(
                f"Expected exactly one model in {stage}."
            )

        version = versions[0]

        if version.status != "READY":
            raise RuntimeError(
                f"Model {version.version} is not ready."
            )

        if version.tags.get("mode") != "DEMONSTRATION":
            raise RuntimeError(
                "Only demonstration models are allowed."
            )

        model_uri = (
            f"models:/{MODEL_NAME}/{version.version}"
        )

        model = mlflow.sklearn.load_model(model_uri)

        models[group] = {
            "model": model,
            "model_name": MODEL_NAME,
            "model_version": str(version.version),
            "model_stage": stage,
        }

        print(
            f"Group {group}: "
            f"Version {version.version} "
            f"({stage}) - LOADED"
        )

    if (
        models["A"]["model_version"]
        == models["B"]["model_version"]
    ):
        raise RuntimeError(
            "A/B models must have different versions."
        )

    return models


if __name__ == "__main__":

    print("DEMO MODEL LOADER")
    print("-" * 60)

    models = load_demo_models()

    print("\nBoth A/B models successfully loaded.")
    print("Real Production registry remains untouched.")
