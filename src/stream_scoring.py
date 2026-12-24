"""Spark Structured Streaming : Kafka -> modèle @production -> MySQL."""
import mlflow.sklearn
import pandas as pd
import pymysql
from mlflow import MlflowClient
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json

from src.preprocessing import FEATURES
from src.producer import TOPIC
from src.validate_data import SCHEMA

MODEL_NAME = "readmission_model"
THRESHOLD = 0.5
INPUT_COLUMNS = ["admission_id", "patient_id", "age", "gender", "chronic_conditions",
                 "previous_stays_12m", "emergency", "length_of_stay", "nb_medications"]
JSON_SCHEMA = ", ".join(
    f"{c} {'STRING' if c in ('admission_id', 'gender') else 'INT'}" for c in INPUT_COLUMNS)
# Même contrat qu'à l'entraînement, sans la cible (inconnue à l'admission)
INPUT_SCHEMA = SCHEMA.remove_columns(["readmitted_30d"])

_cache = {"version": None, "model": None}


def production_model():
    """Recharge le modèle seulement si l'alias @production a changé."""
    version = int(MlflowClient().get_model_version_by_alias(MODEL_NAME, "production").version)
    if version != _cache["version"]:
        _cache["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
        _cache["version"] = version
        print(f"Modèle chargé : version {version}")
    return _cache["model"], version


def keep_valid(df: pd.DataFrame) -> pd.DataFrame:
    """Écarte les lignes incomplètes ou hors contrat."""
    df = df.dropna().drop_duplicates("admission_id", keep="last")
    ints = [c for c in INPUT_COLUMNS if c not in ("admission_id", "gender")]
    df = df.astype({c: "int64" for c in ints}).reset_index(drop=True)
    try:
        INPUT_SCHEMA.validate(df, lazy=True)
    except Exception as err:
        bad = err.failure_cases["index"].dropna().astype(int)
        df = df.drop(index=bad)
    return df


def score(df: pd.DataFrame, model, version: int) -> pd.DataFrame:
    out = df[INPUT_COLUMNS].copy()
    out["risk_score"] = model.predict_proba(df[FEATURES])[:, 1]
    out["high_risk"] = (out["risk_score"] >= THRESHOLD).astype(int)
    out["model_version"] = version
    return out


def write_mysql(df: pd.DataFrame):
    cols = list(df.columns)
    sql = (f"INSERT INTO admission_scores ({', '.join(cols)}) "
           f"VALUES ({', '.join(['%s'] * len(cols))}) "
           "ON DUPLICATE KEY UPDATE risk_score=VALUES(risk_score), "
           "high_risk=VALUES(high_risk), model_version=VALUES(model_version)")
    rows = df.astype(object).values.tolist()
    conn = pymysql.connect(host="127.0.0.1", port=3307, user="root",
                           password="root", database="hospital")
    try:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()
    finally:
        conn.close()


def process_batch(batch_df, batch_id):
    df = keep_valid(batch_df.toPandas())
    if df.empty:
        return
    model, version = production_model()
    write_mysql(score(df, model, version))
    print(f"Lot {batch_id} : {len(df)} admissions scorées (modèle v{version})")


def main():
    spark = (SparkSession.builder.appName("readmission-scoring").master("local[2]")
             .config("spark.hadoop.fs.defaultFS", "file:///")
             .config("spark.jars.packages",
                     "org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", "localhost:9092")
           .option("subscribe", TOPIC)
           .option("startingOffsets", "earliest")
           .load())
    admissions = raw.select(
        from_json(col("value").cast("string"), JSON_SCHEMA).alias("a")).select("a.*")

    (admissions.writeStream.foreachBatch(process_batch)
     .option("checkpointLocation", "checkpoints/scoring")
     .trigger(processingTime="5 seconds")
     .start()
     .awaitTermination())


if __name__ == "__main__":
    main()
