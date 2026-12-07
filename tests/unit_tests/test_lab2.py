"""Offline unit tests: no network or tracking server required."""
from pathlib import Path

import pandas as pd
import pytest
from salary_prediction.commons.constants import COLUMNS, NUMERIC, CATEGORICAL
from salary_prediction.io.config_loader import load_dataset_catalog
from salary_prediction.job.preprocessing import clean_adult, normalize_salary, validate_adult
from salary_prediction.job.splitting import split_train_test
from salary_prediction.job.training import make_pipeline
from salary_prediction.job.evaluation import evaluate_model
from salary_prediction.job.inference import predict_records


def _rows(n=30):
    rows = []
    for i in range(n):
        data = {c: "private" for c in CATEGORICAL}
        data.update({"age": 20+i, "fnlwgt": 100000+i*23, "education_num": 4+i%12,
                     "capital_gain": i*100, "capital_loss": 0, "hours_per_week": 35+i%7})
        data["salary"] = ">50K." if i % 2 else " <=50K "
        rows.append(data)
    return pd.DataFrame(rows, columns=COLUMNS)


def test_catalog_loads_adult_settings(tmp_path):
    path = tmp_path / "catalog.yaml"
    path.write_text("datasets:\n  adult:\n    raw_path: data/raw/adult.csv\n    target_column: salary\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required catalog key"):
        load_dataset_catalog(path)
    path.write_text("""datasets:
  adult:
    name: adult
    raw_path: data/raw/adult.csv
    processed_path: data/processed/a.parquet
    delta_path: data/processed/delta
    target_column: salary
    test_size: 0.2
    random_seed: 42
""", encoding="utf-8")
    assert load_dataset_catalog(path).datasets.adult.target_column == "salary"


def test_catalog_missing_file():
    with pytest.raises(FileNotFoundError):
        load_dataset_catalog("does-not-exist.yml")


def test_cleaning_missing_and_duplicates():
    raw = _rows(10)
    raw.loc[1, "workclass"] = "?"
    raw = pd.concat([raw, raw.iloc[[2]]], ignore_index=True)
    cleaned = clean_adult(raw)
    assert len(cleaned) == 9
    assert cleaned.isna().sum().sum() == 0
    assert set(cleaned.salary) == {"<=50k", ">50k"}


def test_salary_normalization_and_invalid_label():
    assert normalize_salary(" >50K. ") == ">50k"
    assert normalize_salary(" <=50K ") == "<=50k"
    with pytest.raises(ValueError, match="Unexpected salary label"):
        normalize_salary("unknown")


def test_schema_rejects_invalid_data():
    pytest.importorskip("pandera")
    df = clean_adult(_rows(10))
    assert len(validate_adult(df)) == 10
    df.loc[0, "age"] = -1
    with pytest.raises(Exception):
        validate_adult(df)


def test_split_is_deterministic_and_stratified():
    df = clean_adult(_rows(40))
    x1, xt1, y1, yt1 = split_train_test(df, 0.2, 42)
    x2, xt2, y2, yt2 = split_train_test(df, 0.2, 42)
    assert x1.index.tolist() == x2.index.tolist()
    assert xt1.index.tolist() == xt2.index.tolist()
    assert not set(x1.index).intersection(xt1.index)
    assert len(yt1) == 8
    assert yt1.value_counts().to_dict() == {"<=50k": 4, ">50k": 4}


def test_models_metrics_structure_and_prediction():
    df = clean_adult(_rows(40))
    x_train, x_test, y_train, y_test = split_train_test(df, 0.2, 42)
    for model_name in ("logistic_regression", "random_forest"):
        model = make_pipeline(model_name)
        model.fit(x_train, y_train)
        result = evaluate_model(model, x_test, y_test)
        assert set(result) == {"accuracy", "precision", "recall", "f1", "confusion_matrix"}
        assert len(result["confusion_matrix"]) == 2
        assert all(0 <= result[key] <= 1 for key in ("accuracy", "precision", "recall", "f1"))
        prediction = predict_records(model, x_test.iloc[:1].to_dict(orient="records"))
        assert prediction[0]["label"] in {"<=50k", ">50k"}
        assert prediction[0]["model_version"] == "local"


def test_prediction_missing_features_rejected():
    with pytest.raises(ValueError, match="Missing model features"):
        predict_records(None, [{"age": 25}])
