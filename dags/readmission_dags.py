"""Réentraînement : sur dérive (toutes les heures) et planifié (chaque semaine)."""
from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PROJECT = Path(__file__).resolve().parents[1]
ENV = {"MLFLOW_TRACKING_URI": "http://localhost:5000",
       "TRAIN_DATA": "data/retrain.csv"}


def task(task_id: str, command: str) -> BashOperator:
    # Les tâches utilisent le .venv du projet, pas celui d'Airflow
    return BashOperator(
        task_id=task_id, env=ENV, append_env=True, cwd=str(PROJECT),
        bash_command=f"source .venv/bin/activate && {command}")


def retraining_tasks():
    data = task("build_data",
                "python -m src.build_retrain_data && dvc add data/retrain.csv")
    train = task("train", "python -m src.train")
    gate = task("quality_gate", "python -m src.quality_gate")
    data >> train >> gate
    return data


common = dict(start_date=datetime(2026, 12, 1), catchup=False, max_active_runs=1)

with DAG("drift_retraining", schedule="@hourly", **common):
    task("drift_check", "python -m src.drift_check") >> retraining_tasks()

with DAG("weekly_retraining", schedule="@weekly", **common):
    retraining_tasks()
