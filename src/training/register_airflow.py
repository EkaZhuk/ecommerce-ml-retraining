from pathlib import Path
import argparse
import json
from datetime import datetime, timezone

from registration_guard import check_registration


PROJECT_ROOT = Path(__file__).resolve().parents[2]

WORKSPACE = PROJECT_ROOT / "airflow_workspace"


def register_candidate(run_id):

    report_directory = WORKSPACE / "reports" / run_id

    gate_path = (
        report_directory / "quality_gate_report.json"
    )

    candidate_path = (
        WORKSPACE / "models" / run_id / "candidate_model.pkl"
    )

    print("AIRFLOW REGISTRATION")
    print("-" * 60)
    print(f"Run ID: {run_id}")

    with gate_path.open(encoding="utf-8") as file:
        gate_report = json.load(file)

    if gate_report["run_id"] != run_id:
        raise RuntimeError("Run ID mismatch.")

    allowed = check_registration(
        gate_path,
        candidate_path,
    )

    if allowed:
        raise RuntimeError(
            "Independent registration workflow is not configured."
        )

    report = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "candidate_file": candidate_path.name,
        "candidate_sha256": gate_report["candidate_sha256"],
        "quality_gate_decision": gate_report[
            "quality_gate_decision"
        ],
        "independent_comparison": gate_report[
            "independent_comparison"
        ],
        "registration_approved": False,
        "registration_status": "BLOCKED",
        "registered_model_version": None,
        "production_version": 1,
        "production_changed": False,
        "reason": (
            "Candidate does not satisfy registration requirements."
        ),
    }

    report_path = (
        report_directory / "registration_report.json"
    )

    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nREGISTRATION COMPLETED")
    print("Registration status: BLOCKED")
    print("Candidate registered: False")
    print("Production model remains unchanged.")
    print(f"Report: {report_path}")

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    register_candidate(args.run_id)
