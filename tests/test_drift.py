from src.build_retrain_data import build
from src.drift_check import check
from src.make_dataset import generate


def test_no_drift_on_normal_data():
    assert not check(generate(10000, 42), generate(600, 7))["drift"]


def test_drift_on_older_patients():
    assert check(generate(10000, 42), generate(600, 7, drift=True))["drift"]


def test_retrain_data_is_valid_and_bigger():
    history = generate(500, 42)
    recent = generate(100, 7, drift=True).drop(columns=["readmitted_30d"])
    assert len(build(history, recent)) == 600
