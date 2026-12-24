"""Compare les admissions récentes aux données d'entraînement avec Evidently.

Code de sortie : 0 = dérive (on réentraîne), 99 = pas de dérive (Airflow saute la suite).
"""
import json
import sys
from pathlib import Path

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.monitoring_data import recent_admissions
from src.preprocessing import FEATURES

DRIFT_SHARE = 0.3  # alerte si au moins 30 % des variables dérivent
MIN_ROWS = 200


def check(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    report = Report(metrics=[DataDriftPreset(drift_share=DRIFT_SHARE)])
    report.run(reference_data=reference[FEATURES], current_data=current[FEATURES])
    Path("reports").mkdir(exist_ok=True)
    report.save_html("reports/drift_report.html")
    r = report.as_dict()["metrics"][0]["result"]
    return {"drift": bool(r["dataset_drift"]),
            "drifted_columns": int(r["number_of_drifted_columns"]),
            "total_columns": int(r["number_of_columns"])}


if __name__ == "__main__":
    current = recent_admissions()
    if len(current) < MIN_ROWS:
        print(f"Pas assez de données ({len(current)} < {MIN_ROWS})")
        sys.exit(99)
    result = check(pd.read_csv("data/raw.csv"), current)
    Path("metrics").mkdir(exist_ok=True)
    Path("metrics/drift.json").write_text(json.dumps(result, indent=2))
    print(result)
    sys.exit(0 if result["drift"] else 99)
