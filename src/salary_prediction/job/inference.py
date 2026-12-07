"""Prediction without refitting and with explicit input validation."""
import pandas as pd
from salary_prediction.commons.constants import FEATURES, NUMERIC, CATEGORICAL


def predict_records(pipeline, records: list[dict], model_version: str = "local") -> list[dict]:
    if not records:
        raise ValueError("At least one record is required")
    df = pd.DataFrame.from_records(records)
    missing = sorted(set(FEATURES) - set(df.columns))
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    features = df[FEATURES].copy()
    if features.isnull().any().any():
        raise ValueError("Missing feature values are not accepted")
    for c in NUMERIC:
        features[c] = pd.to_numeric(features[c], errors="raise")
    for c in NUMERIC:
        if features[c].lt(0).any():
            raise ValueError(f"Negative values are invalid for {c}")
    for c in CATEGORICAL:
        if not features[c].map(lambda v: isinstance(v, str) and bool(v.strip()) and v.strip() != "?").all():
            raise ValueError(f"Invalid categorical value for {c}")
        features[c] = features[c].str.strip().str.lower()
    labels = pipeline.predict(features)
    proba = pipeline.predict_proba(features) if hasattr(pipeline, "predict_proba") else None
    classes = list(pipeline.classes_) if hasattr(pipeline, "classes_") else []
    positive_index = classes.index(">50k") if ">50k" in classes else None
    return [{"label": str(y), "probability_above_50k": (
        float(proba[i, positive_index]) if proba is not None and positive_index is not None else None
    ), "model_version": model_version} for i, y in enumerate(labels)]
