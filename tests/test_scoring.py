from sklearn.linear_model import LogisticRegression

from src.make_dataset import generate
from src.preprocessing import FEATURES, TARGET, build_pipeline
from src.stream_scoring import keep_valid, score


def test_invalid_rows_are_removed_and_valid_rows_scored():
    train = generate(500, 42)
    model = build_pipeline(LogisticRegression()).fit(train[FEATURES], train[TARGET])
    new = generate(20, 7).drop(columns=[TARGET])
    new.loc[0, "age"] = 250
    new.loc[1, "gender"] = "X"
    out = score(keep_valid(new), model, 1)
    assert len(out) == 18
    assert out.risk_score.between(0, 1).all()
