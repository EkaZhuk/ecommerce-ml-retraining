
from pathlib import Path

from registration_guard import check_registration
from model_integrity import calculate_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_PATH = PROJECT_ROOT / "models"
REPORTS_PATH = PROJECT_ROOT / "reports"

MODEL_NAME = "ecommerce_purchase_classifier"


def register_model(candidate_version):

    print("\nMODEL REGISTRATION")
    print("-" * 50)

    candidate_path = (
        MODELS_PATH
        / f"version_{candidate_version}.pkl"
    )

    report_path = (
        REPORTS_PATH
        / f"version_{candidate_version}_validation.json"
    )

    print(f"Model name: {MODEL_NAME}")
    print(f"Candidate version: {candidate_version}")
    print(f"Candidate file: {candidate_path.name}")

    # Check required files
    if not candidate_path.is_file():

        raise FileNotFoundError(
            f"Candidate not found: {candidate_path}"
        )

    if not report_path.is_file():

        raise FileNotFoundError(
            f"Evaluation report not found: {report_path}"
        )

    # Calculate candidate hash
    candidate_hash = calculate_sha256(
        candidate_path
    )

    print(f"Candidate SHA256: {candidate_hash}")

    # Check registration requirements
    registration_allowed = check_registration(
        report_path,
        candidate_path,
    )

    if not registration_allowed:

        print("\nMODEL REGISTRATION REJECTED")
        print("Candidate was not registered in MLflow.")
        print("Production model remains unchanged.")

        return False

    # Temporary safety restriction
    # Independent evaluation is not available yet
    print("\nMODEL REGISTRATION BLOCKED")

    print(
        "Independent evaluation must be verified "
        "before MLflow registration."
    )

    print("Production model remains unchanged.")

    return False


if __name__ == "__main__":

    result = register_model(
        candidate_version=3
    )

    print(f"\nRegistration result: {result}")

    raise SystemExit(0 if result else 1)
