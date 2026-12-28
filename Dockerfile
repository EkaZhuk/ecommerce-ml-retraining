FROM apache/airflow:2.10.5-python3.11

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/ml-venv \
    && chown -R airflow:0 /opt/ml-venv

COPY --chown=airflow:0 requirements-airflow.txt /tmp/requirements-airflow.txt

USER airflow

RUN /opt/ml-venv/bin/python -m pip install --upgrade pip \
    && /opt/ml-venv/bin/python -m pip install --no-cache-dir -r /tmp/requirements-airflow.txt \
    && /opt/ml-venv/bin/python -m pip check
