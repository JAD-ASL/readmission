"""Envoie de nouvelles admissions dans Kafka (mode normal ou --drift)."""
import argparse
import json
import time

from kafka import KafkaProducer

from src.make_dataset import generate

TOPIC = "admissions"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--rate", type=float, default=5, help="messages par seconde")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    df = generate(args.n, args.seed, args.drift).drop(columns=["readmitted_30d"])
    mode = "D" if args.drift else "N"
    df["admission_id"] = [f"{mode}{args.seed}-{i:05d}" for i in range(len(df))]

    producer = KafkaProducer(bootstrap_servers="localhost:9092",
                             value_serializer=lambda v: json.dumps(v).encode())
    for row in df.to_dict(orient="records"):
        producer.send(TOPIC, row)
        time.sleep(1 / args.rate)
    producer.flush()
    print(f"{len(df)} admissions envoyées")
