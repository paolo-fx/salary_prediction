import numpy as np
import pandas as pd
import pytest

from salary_prediction.commons.constants import CATEGORICAL, NUMERIC
from salary_prediction.job.monitoring import compare_batches


@pytest.fixture
def batch():
    return pd.DataFrame({**{c: np.arange(200) for c in NUMERIC},
                         **{c: ["private"] * 200 for c in CATEGORICAL}})


def test_identical_batch_no_drift(batch):
    result = compare_batches(batch, batch.copy())
    assert result["status"] == "ok"
    assert result["alert_count"] == 0


def test_numeric_and_categorical_drift(batch):
    current = batch.copy()
    current["age"] += 500
    current["workclass"] = "other"
    report = compare_batches(batch, current)
    alerts = {item["feature"] for item in report["features"] if item["alert"]}
    assert alerts == {"age", "workclass"}
    assert report["status"] == "alert"


def test_invalid_and_missing_values(batch):
    current = batch.copy()
    current["age"] = np.nan
    report = compare_batches(batch, current)
    age = next(item for item in report["features"] if item["feature"] == "age")
    assert age["distance"] is None
    assert age["current_missing_rate"] == 1
    assert age["alert"]


def test_small_batch_and_missing_columns(batch):
    assert compare_batches(batch, batch.iloc[:5])["status"] == "insufficient_sample"
    with pytest.raises(ValueError, match="missing columns"):
        compare_batches(batch, batch.drop(columns=["age"]))
