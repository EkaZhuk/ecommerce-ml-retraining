from datetime import datetime, timedelta, timezone
import json
import re
import subprocess

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.bash import BashOperator
from airflow.operators.python import (
    PythonOperator,
    BranchPythonOperator,
)
from airflow.utils.trigger_rule import TriggerRule


PROJECT_ROOT = "/opt/airflow/project"
ML_PYTHON = "/opt/ml-venv/bin/python"

default_args = {
    "owner": "mlops",
    "retries": 0,
}


def choose_retraining_branch(**context):

    conf = context["dag_run"].conf or {}

    if conf.get("demo_retraining") is True:

        decision = {
            "decision": "RETRAIN",
            "mode": "DEMONSTRATION",
            "reason": "Explicit demonstration override",
            "actual_drift_detected": None,
        }

        context["ti"].xcom_push(
            key="drift_result",
            value=decision,
        )

        print("DEMONSTRATION MODE: Retraining requested.")
        print("Actual drift threshold is not being changed.")

        return "retraining_required"

    result = subprocess.run(
        [
            ML_PYTHON,
            "-c",
            (
                "import json; "
                "from drift_decision import make_drift_decision; "
                "print(json.dumps(make_drift_decision()))"
            ),
        ],
        cwd=f"{PROJECT_ROOT}/src/monitoring",
        capture_output=True,
        text=True,
        check=True,
        timeout=240,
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


def execute_script(script_name, run_id=None, timeout=300):

    command = [
        ML_PYTHON,
        f"{PROJECT_ROOT}/src/training/{script_name}",
    ]

    if run_id is not None:
        command.extend(["--run-id", run_id])

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    print(result.stdout)
    print(result.stderr)

    result.check_returncode()

    return result.stdout


def retrain_model():

    output = execute_script(
        "train_airflow.py",
        timeout=1700,
    )

    run_ids = set(re.findall(
        r"Run ID: (\d{8}_\d{6}_[a-f0-9]{8})",
        output,
    ))

    if len(run_ids) != 1:
        raise RuntimeError(
            "Unable to identify unique training run."
        )

    run_id = run_ids.pop()

    print(f"Training run ID: {run_id}")

    return run_id


def evaluate_model(**context):

    run_id = context["ti"].xcom_pull(
        task_ids="retraining_required"
    )

    if not run_id:
        raise RuntimeError("Missing training run ID.")

    execute_script(
        "evaluate_airflow.py",
        run_id=run_id,
    )


def evaluate_quality_gate(**context):

    run_id = context["ti"].xcom_pull(
        task_ids="retraining_required"
    )

    if not run_id:
        raise RuntimeError("Missing training run ID.")

    execute_script(
        "quality_gate_airflow.py",
        run_id=run_id,
    )


def register_model(**context):

    run_id = context["ti"].xcom_pull(
        task_ids="retraining_required"
    )

    if not run_id:
        raise RuntimeError("Missing training run ID.")

    execute_script(
        "register_airflow.py",
        run_id=run_id,
    )


with DAG(
    dag_id="ml_retraining_pipeline",
    description="Automated ML retraining and quality gate",
    default_args=default_args,
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "retraining", "monitoring"],
) as dag:

    start = EmptyOperator(
        task_id="start",
    )

    check_data_drift = BashOperator(
        task_id="check_data_drift",
        bash_command=(
            f"{ML_PYTHON} "
            f"{PROJECT_ROOT}/src/monitoring/data_drift.py"
        ),
        execution_timeout=timedelta(minutes=5),
    )

    drift_decision = BranchPythonOperator(
        task_id="drift_decision",
        python_callable=choose_retraining_branch,
        execution_timeout=timedelta(minutes=5),
    )

    skip_retraining = BashOperator(
        task_id="skip_retraining",
        bash_command="echo 'No significant drift. Retraining skipped.'",
    )

    retraining_required = PythonOperator(
        task_id="retraining_required",
        python_callable=retrain_model,
        execution_timeout=timedelta(minutes=30),
    )

    model_evaluation = PythonOperator(
        task_id="model_evaluation",
        python_callable=evaluate_model,
        execution_timeout=timedelta(minutes=6),
    )

    quality_gate = PythonOperator(
        task_id="quality_gate",
        python_callable=evaluate_quality_gate,
        execution_timeout=timedelta(minutes=6),
    )

    model_registration = PythonOperator(
        task_id="model_registration",
        python_callable=register_model,
        execution_timeout=timedelta(minutes=5),
    )

    finish = EmptyOperator(
        task_id="finish",
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    start >> check_data_drift >> drift_decision

    drift_decision >> [skip_retraining, retraining_required]

    retraining_required >> model_evaluation >> quality_gate >> model_registration

    [skip_retraining, model_registration] >> finish
