"""Contrat de données Pandera : bloque le pipeline si les données sont invalides."""
import sys

import pandas as pd
import pandera as pa

SCHEMA = pa.DataFrameSchema(
    {
        "admission_id": pa.Column(str, unique=True),
        "patient_id": pa.Column(int, pa.Check.ge(1)),
        "age": pa.Column(int, pa.Check.in_range(18, 100)),
        "gender": pa.Column(str, pa.Check.isin(["F", "M"])),
        "chronic_conditions": pa.Column(int, pa.Check.in_range(0, 8)),
        "previous_stays_12m": pa.Column(int, pa.Check.in_range(0, 15)),
        "emergency": pa.Column(int, pa.Check.isin([0, 1])),
        "length_of_stay": pa.Column(int, pa.Check.in_range(1, 60)),
        "nb_medications": pa.Column(int, pa.Check.in_range(0, 30)),
        "readmitted_30d": pa.Column(int, pa.Check.isin([0, 1])),
    },
    strict=True,
)

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw.csv"
    try:
        SCHEMA.validate(pd.read_csv(path), lazy=True)
    except pa.errors.SchemaErrors as err:
        print("Données INVALIDES :")
        print(err.failure_cases[["column", "check", "failure_case"]].head(10))
        sys.exit(1)
    print(f"Données valides : {path}")
