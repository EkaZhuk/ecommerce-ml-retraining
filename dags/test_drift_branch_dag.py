from datetime import datetime, timezone
import json
import subprocess

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator
from airflow.utils.trigger_rule import TriggerRule


ML_PYTHON = "/opt/ml-venv/bin/python"
MONITORING_PATH = "/opt/airflow/project/src/monitoring"


def test_significant_drift(**context):

    script = """
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from drift_decision import (
    make_drift_decision,
    EXPECTED_FEATURES,
)

with TemporaryDirectory() as temp_dir:

    report_path = Path(temp_dir) / "test_drift.csv"

    report = pd.DataFrame({
        "feature": sorted(EXPECTED_FEATURES),
        "psi": 0.01,
        "status": "Stable",
    })

    report.loc[
        report["feature"] == "Browser",
        ["psi", "status"]
    ] = [0.35, "Significant drift"]

    report.to_csv(report_path, index=False)

    result = make_drift_decision(report_path)

    print(json.dumps(result))
"""

    result = subprocess.run(
        [ML_PYTHON, "-c", script],
        cwd=MONITORING_PATH,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )

    print(result.stdout)

    decision = json.loads(
        result.stdout.strip().splitlines()[-1]
    )

    context["ti"].xcom_push(
        key="drift_result",
        value=decision,
    )

    if decision["decision"] == "RETRAIN":
        return "retraining_required"

    if decision["decision"] == "SKIP_RETRAINING":
        return "skip_retraining"

    raise ValueError("Unknown drift decision.")


with DAG(
    dag_id="test_significant_drift",
    description="Test retraining branch with synthetic PSI",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "testing", "drift"],
) as dag:

    start = EmptyOperator(
        task_id="start",
    )

    drift_decision = BranchPythonOperator(
        task_id="drift_decision",
        python_callable=test_significant_drift,
    )

    skip_retraining = EmptyOperator(
        task_id="skip_retraining",
    )

    retraining_required = EmptyOperator(
        task_id="retraining_required",
    )

    finish = EmptyOperator(
        task_id="finish",
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    start >> drift_decision

    drift_decision >> [
        skip_retraining,
        retraining_required,
    ]

    [
        skip_retraining,
        retraining_required,
    ] >> finish
