
from pathlib import Path
import hashlib


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_PATH = PROJECT_ROOT / "models"


def calculate_sha256(model_path):

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    sha256 = hashlib.sha256()

    with model_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(8192),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_model_integrity(
    model_path,
    expected_hash,
):

    actual_hash = calculate_sha256(model_path)

    return actual_hash == expected_hash


if __name__ == "__main__":

    print("MODEL INTEGRITY CHECK")
    print("-" * 60)

    for model_file in sorted(
        MODELS_PATH.glob("version_*.pkl")
    ):

        model_hash = calculate_sha256(model_file)

        print(f"\nModel: {model_file.name}")
        print(f"SHA256: {model_hash}")

    print("\nMODEL INTEGRITY CHECK COMPLETED")
