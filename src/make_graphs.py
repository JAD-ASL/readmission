"""Graphiques du projet : courbe ROC, poids des variables, dérive de l'âge."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
import pandas as pd
import yaml
from sklearn.metrics import RocCurveDisplay, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from src.make_dataset import generate
from src.preprocessing import FEATURES, TARGET
from src.train import make_model, suggest

DARK, TEAL = "#11363E", "#0E8C8C"
OUT = Path("reports/graphs")


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=200)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("params.yaml"))["train"]
    df = generate(10000, 42)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=cfg["test_size"],
        random_state=cfg["seed"], stratify=df[TARGET])

    # Même recherche que train.py, sans MLflow
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    study.optimize(lambda t: cross_val_score(
        make_model(suggest(t), cfg["seed"]), X_train, y_train,
        cv=3, scoring="roc_auc").mean(), n_trials=cfg["n_trials"])
    model = make_model(study.best_params, cfg["seed"]).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    print(study.best_params["model"], round(roc_auc_score(y_test, proba), 4))

    RocCurveDisplay.from_predictions(y_test, proba, name="Modèle retenu", color=TEAL)
    plt.plot([0, 1], [0, 1], "--", color="grey", label="Hasard (0,5)")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title("Courbe ROC sur le jeu de test", color=DARK)
    plt.legend(loc="lower right")
    save("roc.png")

    if study.best_params["model"] == "logreg":
        names = [n.split("__")[1] for n in model["prep"].get_feature_names_out()]
        weights = pd.Series(model["clf"].coef_[0], index=names)
        weights = weights[~weights.index.str.startswith("gender")].sort_values()
        weights.plot.barh(color=TEAL, figsize=(8, 4.5))
        plt.title("Poids des variables (standardisées)", color=DARK)
        save("poids.png")

    plt.figure(figsize=(8, 4.5))
    for drift, label, color in [(False, "Normal", DARK), (True, "Dérive", TEAL)]:
        plt.hist(generate(10000, 42, drift)["age"], bins=30, range=(18, 100),
                 alpha=0.6, label=label, color=color)
    plt.xlabel("Âge")
    plt.ylabel("Nombre de patients")
    plt.title("Âge des patients : normal et dérive", color=DARK)
    plt.legend()
    save("derive_age.png")


if __name__ == "__main__":
    main()
