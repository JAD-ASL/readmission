import pandas as pd
import pandera as pa
import pytest

from src.make_dataset import generate
from src.validate_data import SCHEMA


def test_reproducible():
    pd.testing.assert_frame_equal(generate(500, 42), generate(500, 42))


def test_drift_is_older():
    assert generate(2000, 42, drift=True).age.mean() > generate(2000, 42).age.mean() + 10


@pytest.mark.parametrize("drift", [False, True])
def test_schema_accepts_generated_data(drift):
    SCHEMA.validate(generate(500, 42, drift))


def test_schema_rejects_bad_age():
    df = generate(100, 42)
    df.loc[0, "age"] = 250
    with pytest.raises(pa.errors.SchemaError):
        SCHEMA.validate(df)
