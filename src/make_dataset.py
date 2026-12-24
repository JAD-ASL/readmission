"""Génère des séjours hospitaliers synthétiques (mode normal ou dérive)."""
import argparse

import numpy as np
import pandas as pd
import yaml


def readmission_proba(df: pd.DataFrame) -> np.ndarray:
    """Relation simulée entre le patient et la réadmission sous 30 jours."""
    logit = (-4.0 + 0.025 * df["age"] + 0.35 * df["chronic_conditions"]
             + 0.55 * df["previous_stays_12m"] + 0.60 * df["emergency"]
             + 0.04 * df["length_of_stay"] + 0.03 * df["nb_medications"])
    return (1 / (1 + np.exp(-logit))).to_numpy()


def generate(n_rows: int, seed: int, drift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Dérive demandée par le sujet : patientèle plus âgée
    age = rng.normal(72 if drift else 57, 12 if drift else 17, n_rows)
    age = age.clip(18, 100).round().astype(int)

    gender = rng.choice(["F", "M"], n_rows)
    # Les maladies chroniques et les antécédents augmentent avec l'âge
    chronic = rng.poisson(0.2 + age / 45).clip(0, 8)
    previous = rng.poisson(0.2 + 0.35 * chronic).clip(0, 15)
    emergency = rng.binomial(1, 0.45, n_rows)
    stay = (1 + rng.gamma(2.0, 1.5 + 0.5 * chronic)).clip(1, 60).round().astype(int)
    meds = rng.poisson(2 + 1.8 * chronic).clip(0, 30)

    features = pd.DataFrame({
        "age": age, "chronic_conditions": chronic, "previous_stays_12m": previous,
        "emergency": emergency, "length_of_stay": stay, "nb_medications": meds})
    readmitted = rng.binomial(1, readmission_proba(features))

    prefix = "D" if drift else "A"
    return pd.DataFrame({
        "admission_id": [f"{prefix}{i:06d}" for i in range(n_rows)],
        "patient_id": rng.integers(1, n_rows // 2 + 2, n_rows),
        "age": age,
        "gender": gender,
        "chronic_conditions": chronic,
        "previous_stays_12m": previous,
        "emergency": emergency,
        "length_of_stay": stay,
        "nb_medications": meds,
        "readmitted_30d": readmitted,
    })


if __name__ == "__main__":
    params = yaml.safe_load(open("params.yaml"))["data"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift", action="store_true", help="patientèle plus âgée")
    parser.add_argument("--out", default="data/raw.csv")
    args = parser.parse_args()

    df = generate(params["n_rows"], params["seed"], args.drift)
    df.to_csv(args.out, index=False)
    print(f"{args.out} : {len(df)} lignes, âge moyen {df.age.mean():.1f}, "
          f"taux de réadmission {df.readmitted_30d.mean():.1%}")
