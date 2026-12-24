"""Lit les admissions récentes scorées dans MySQL."""
import pandas as pd
import pymysql

from src.preprocessing import FEATURES


def recent_admissions(n: int = 600) -> pd.DataFrame:
    conn = pymysql.connect(host="127.0.0.1", port=3307, user="root",
                           password="root", database="hospital")
    try:
        with conn.cursor() as cur:
            cols = ["admission_id", "patient_id"] + FEATURES
            cur.execute(f"SELECT {', '.join(cols)} FROM admission_scores "
                        "ORDER BY scored_at DESC, admission_id DESC LIMIT %s", (n,))
            return pd.DataFrame(cur.fetchall(), columns=cols)
    finally:
        conn.close()
