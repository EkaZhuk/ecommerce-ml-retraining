
from pathlib import Path
import re

import pandas as pd

from pycaret.classification import (
    setup,
    compare_models,
    pull,
    save_model,
    finalize_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed_v2"

TRAIN_PATH = DATA_PATH / "train.csv"
VALIDATION_PATH = DATA_PATH / "validation.csv"

MODELS_PATH = PROJECT_ROOT / "models"

MODELS_PATH.mkdir(exist_ok=True)


def get_next_version():

    versions = []

    for model_file in MODELS_PATH.glob("version_*.pkl"):

        match = re.fullmatch(
            r"version_(\d+)",
            model_file.stem,
        )

        if match:
            versions.append(int(match.group(1)))

    return max(versions, default=0) + 1


def train_model():

    print("Loading training data...")

    train_data = pd.read_csv(TRAIN_PATH)

    validation_data = pd.read_csv(VALIDATION_PATH)

    print(f"Training rows: {len(train_data)}")
    print(f"Validation rows: {len(validation_data)}")
    print(f"Columns: {len(train_data.columns)}")

    print("\nSetting up PyCaret...")

    setup(
        data=train_data,
        test_data=validation_data,
        target="Revenue",
        index=False,
        session_id=42,
        fold=5,
        log_experiment=True,
        experiment_name="ecommerce_purchase_prediction",
        fix_imbalance=True,
        verbose=False,
    )

    print("\nComparing models...")

    best_model = compare_models(
        sort="AUC",
        include=["lr", "dt", "rf", "gbc"],
        verbose=True,
    )

    results = pull()

    print("\nMODEL COMPARISON RESULTS")
    print(results)

    print("\nBEST MODEL")
    print(best_model)

    print("\nMODEL TYPE:")
    print(type(best_model))

    print("\nMODEL PARAMETERS:")
    print(best_model.get_params())

    # Determine next available local version
    version = get_next_version()

    version_path = MODELS_PATH / f"version_{version}"

    # Protect existing model artifacts
    if version_path.with_suffix(".pkl").exists():
        raise FileExistsError(
            f"Model already exists: {version_path}.pkl"
        )

    # Save candidate without updating Production
    save_model(
        best_model,
        str(version_path),
    )

    print("\nTRAINING COMPLETED!")
    print(f"Candidate version: {version}")
    print(f"Candidate model: {version_path}.pkl")

    print("\nExisting models remain unchanged.")
    print("Candidate is not registered in MLflow.")
    print("Quality Gate evaluation is required.")


if __name__ == "__main__":
    train_model()
