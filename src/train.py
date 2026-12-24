"""Recherche Optuna (régression logistique ou GBT), suivie dans MLflow."""
import json
import os
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from src.preprocessing import FEATURES, TARGET, build_pipeline

MODEL_NAME = "readmission_model"


def make_model(p: dict, seed: int):
    if p["model"] == "logreg":
        clf = LogisticRegression(C=p["C"], max_iter=1000)
    else:
        clf = GradientBoostingClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            learning_rate=p["learning_rate"], random_state=seed)
    return build_pipeline(clf)


def suggest(trial) -> dict:
    p = {"model": trial.suggest_categorical("model", ["logreg", "gbt"])}
    if p["model"] == "logreg":
        p["C"] = trial.suggest_float("C", 0.01, 10, log=True)
    else:
        p["n_estimators"] = trial.suggest_int("n_estimators", 50, 200)
        p["max_depth"] = trial.suggest_int("max_depth", 2, 4)
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
    return p


def git_commit() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "inconnu"


def main():
    cfg = yaml.safe_load(open("params.yaml"))["train"]
    df = pd.read_csv(os.getenv("TRAIN_DATA", "data/raw.csv"))
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=cfg["test_size"],
        random_state=cfg["seed"], stratify=df[TARGET])

    def objective(trial):
        p = suggest(trial)
        with mlflow.start_run(nested=True, run_name=f"trial-{trial.number}"):
            auc = cross_val_score(make_model(p, cfg["seed"]), X_train, y_train,
                                  cv=3, scoring="roc_auc").mean()
            mlflow.log_params(p)
            mlflow.log_metric("cv_auc", auc)
        return auc

    mlflow.set_experiment("readmission")
    with mlflow.start_run(run_name="optuna-search"):
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
        study.optimize(objective, n_trials=cfg["n_trials"])

        best = study.best_params
        model = make_model(best, cfg["seed"]).fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_test, proba)

        mlflow.log_params(best)
        mlflow.log_metrics({"best_cv_auc": study.best_value, "test_auc": test_auc})
        mlflow.set_tags({"git_commit": git_commit()})
        info = mlflow.sklearn.log_model(
            model, "model", registered_model_name=MODEL_NAME,
            signature=infer_signature(X_test, proba))

    Path("metrics").mkdir(exist_ok=True)
    result = {"model": best["model"], "test_auc": round(test_auc, 4),
              "model_version": int(info.registered_model_version)}
    Path("metrics/metrics.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
