"""Batch monitoring: descriptive drift distances, not significance tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from salary_prediction.commons.constants import CATEGORICAL, FEATURES, NUMERIC


def _numeric(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _categorical(series):
    values = series.astype("string").str.strip().str.lower()
    return values.replace({"": pd.NA, "?": pd.NA, "nan": pd.NA})


def _ks_distance(left, right):
    a = np.sort(left.dropna().to_numpy(dtype=float))
    b = np.sort(right.dropna().to_numpy(dtype=float))
    if not len(a) or not len(b):
        return None
    grid = np.union1d(a, b)
    return float(np.max(np.abs(
        np.searchsorted(a, grid, side="right") / len(a)
        - np.searchsorted(b, grid, side="right") / len(b)
    )))


def _total_variation(left, right):
    a = left.dropna().value_counts(normalize=True)
    b = right.dropna().value_counts(normalize=True)
    if a.empty or b.empty:
        return None
    a, b = a.align(b, join="outer", fill_value=0)
    return float((a - b).abs().sum() / 2)


def compare_batches(reference: pd.DataFrame, current: pd.DataFrame,
                    drift_threshold: float = 0.20,
                    missing_threshold: float = 0.05,
                    min_rows: int = 100) -> dict:
    """Compare features using KS distance (numeric) and TVD (categorical).
    
    Thresholds are classroom defaults, not statistically calibrated alarms.
    No individual records or category values are returned.
    """
    if not (0 < drift_threshold <= 1 and 0 <= missing_threshold <= 1 and min_rows >= 1):
        raise ValueError("Invalid monitoring thresholds")
    for name, frame in (("reference", reference), ("current", current)):
        missing = sorted(set(FEATURES) - set(frame.columns))
        if missing or frame.empty:
            raise ValueError(f"{name}: empty batch or missing columns {missing}")
    rows = []
    for feature in FEATURES:
        numeric = feature in NUMERIC
        normalize = _numeric if numeric else _categorical
        a, b = normalize(reference[feature]), normalize(current[feature])
        distance = _ks_distance(a, b) if numeric else _total_variation(a, b)
        missing_ref = float(a.isna().mean())
        missing_current = float(b.isna().mean())
        quality_alert = missing_current > missing_threshold
        drift_alert = distance is None or distance >= drift_threshold
        rows.append({
            "feature": feature,
            "metric": "KS" if numeric else "TVD",
            "distance": distance,
            "reference_missing_rate": missing_ref,
            "current_missing_rate": missing_current,
            "alert": bool(quality_alert or drift_alert),
        })
    sufficient = min(len(reference), len(current)) >= min_rows
    return {
        "status": "insufficient_sample" if not sufficient else
                  ("alert" if any(r["alert"] for r in rows) else "ok"),
        "reference_rows": len(reference), "current_rows": len(current),
        "drift_threshold": drift_threshold, "missing_threshold": missing_threshold,
        "min_rows": min_rows, "features": rows,
        "alert_count": sum(r["alert"] for r in rows),
    }
