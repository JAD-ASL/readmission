from sklearn.linear_model import LogisticRegression

from src.make_dataset import generate
from src.preprocessing import FEATURES, TARGET, build_pipeline


def test_pipeline_returns_probabilities():
    df = generate(500, 42)
    model = build_pipeline(LogisticRegression()).fit(df[FEATURES], df[TARGET])
    proba = model.predict_proba(df[FEATURES])[:, 1]
    assert len(proba) == len(df)
    assert ((proba >= 0) & (proba <= 1)).all()
