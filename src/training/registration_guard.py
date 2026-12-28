
from pathlib import Path
import json

from model_integrity import verify_model_integrity


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_PATH = PROJECT_ROOT / "models"

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "version_3_validation.json"
)


def check_registration(report_path, candidate_path):

    print("\nREGISTRATION GUARD")
    print("-" * 50)

    report_path = Path(report_path)
    candidate_path = Path(candidate_path)

    with report_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    checks = {
        "Candidate file matches report": (
            report.get("candidate_file")
            == candidate_path.name
        ),

        "Model integrity passed": (
            report.get("model_integrity")
            == "PASSED"
        ),

        "Dataset integrity passed": (
            report.get("dataset_integrity")
            == "PASSED"
        ),

        "Candidate SHA256 matches": (
            verify_model_integrity(
                candidate_path,
                report.get("candidate_sha256"),
            )
        ),

        "Quality Gate accepted": (
            report.get("quality_gate_decision")
            == "ACCEPT"
        ),

        "Independent comparison performed": (
            report.get("independent_comparison")
            is True
        ),

        "Registration approved": (
            report.get("registration_approved")
            is True
        ),
    }

    for check_name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{check_name}: {status}")

    if all(checks.values()):

        print("\nReport checks: PASSED")

        return True

    print("\nREGISTRATION BLOCKED")

    print(
        "Candidate does not satisfy "
        "all registration requirements."
    )

    return False


if __name__ == "__main__":

    candidate_path = MODELS_PATH / "version_3.pkl"

    result = check_registration(
        REPORT_PATH,
        candidate_path,
    )

    print(f"\nGuard result: {result}")
