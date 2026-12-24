"""Données de réentraînement = historique + admissions récentes étiquetées.

En réalité l'étiquette n'est connue qu'après 30 jours : ici on la SIMULE.
"""
import numpy as np
import pandas as pd

from src.make_dataset import readmission_proba
from src.monitoring_data import recent_admissions
from src.preprocessing import TARGET
from src.validate_data import SCHEMA


def build(history: pd.DataFrame, recent: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    recent = recent.copy()
    rng = np.random.default_rng(seed)
    recent[TARGET] = rng.binomial(1, readmission_proba(recent))
    data = pd.concat([history, recent[history.columns]], ignore_index=True)
    return SCHEMA.validate(data.drop_duplicates("admission_id", keep="last"))


if __name__ == "__main__":
    data = build(pd.read_csv("data/raw.csv"), recent_admissions(2000))
    data.to_csv("data/retrain.csv", index=False)
    print(f"data/retrain.csv : {len(data)} lignes")
