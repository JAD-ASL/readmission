"""Préparation des features, identique à l'entraînement et au scoring."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "chronic_conditions", "previous_stays_12m", "emergency",
           "length_of_stay", "nb_medications"]
CATEGORICAL = ["gender"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "readmitted_30d"


def build_pipeline(classifier) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("clf", classifier)])
