from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.bash import BashOperator


default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}


with DAG(
    dag_id="ml_environment_check",
    description="Check ML environment inside Airflow Docker container",
    default_args=default_args,
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "testing", "environment"],
) as dag:

    start = EmptyOperator(
        task_id="start",
    )

    check_ml_environment = BashOperator(
        task_id="check_ml_environment",
        bash_command=(
            "/opt/ml-venv/bin/python "
            "/opt/airflow/project/src/test_ml_environment.py"
        ),
        execution_timeout=timedelta(minutes=5),
    )

    finish = EmptyOperator(
        task_id="finish",
    )

    start >> check_ml_environment >> finish
