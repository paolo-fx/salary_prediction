"""Descriptive subgroup evaluation on out-of-fold predictions."""
from __future__ import annotations

import pandas as pd

from salary_prediction.commons.constants import NEGATIVE, POSITIVE


def _ratio(n, d):
    return float(n / d) if d else None


def _gap(rows, metric):
    values = [r[metric] for r in rows if r["eligible"] and r[metric] is not None]
    return float(max(values) - min(values)) if len(values) >= 2 else None


def subgroup_report(frame: pd.DataFrame, y_true, y_pred,
                    group_columns=("sex", "race"), min_group_size=100,
                    min_class_size=20) -> dict:
    """Compare aggregate error rates; suppress unstable or tiny groups.

    Gaps are descriptive, unweighted, and not a fairness certification.
    """
    if min_group_size < 1 or min_class_size < 1 or not len(frame):
        raise ValueError("Invalid group sample requirements")
    if len(frame) != len(y_true) or len(frame) != len(y_pred):
        raise ValueError("Features and predictions must have equal length")
    if not set(group_columns).issubset(frame.columns):
        raise ValueError("Missing subgroup column")
    truth = pd.Series(list(y_true))
    pred = pd.Series(list(y_pred))
    if not truth.isin([NEGATIVE, POSITIVE]).all() or not pred.isin([NEGATIVE, POSITIVE]).all():
        raise ValueError("Unexpected income label")
    data = frame[list(group_columns)].reset_index(drop=True).copy()
    data["_truth"] = truth.eq(POSITIVE)
    data["_pred"] = pred.eq(POSITIVE)
    result = {}
    for column in group_columns:
        groups = []
        suppressed = 0
        suppressed_rows = 0
        for name, group in data.groupby(column, dropna=False, observed=True):
            n = len(group)
            if n < min_group_size:
                suppressed += 1
                suppressed_rows += n
                continue
            t, p = group["_truth"], group["_pred"]
            tp, tn = int((t & p).sum()), int((~t & ~p).sum())
            fp, fn = int((~t & p).sum()), int((t & ~p).sum())
            eligible = tp + fn >= min_class_size and tn + fp >= min_class_size
            groups.append({
                "group": str(name), "rows": n, "eligible": bool(eligible),
                "positive_prediction_rate": _ratio(tp + fp, n),
                "accuracy": _ratio(tp + tn, n),
                "true_positive_rate": _ratio(tp, tp + fn) if eligible else None,
                "false_positive_rate": _ratio(fp, fp + tn) if eligible else None,
                "f1": _ratio(2 * tp, 2 * tp + fp + fn) if eligible else None,
            })
        result[column] = {
            "groups": groups,
            "suppressed_groups": suppressed,
            "suppressed_rows": suppressed_rows,
            "max_gap": {metric: _gap(groups, metric) for metric in
                        ("positive_prediction_rate", "true_positive_rate",
                         "false_positive_rate", "f1")},
        }
    return {"rows": len(data), "min_group_size": min_group_size,
            "min_class_size": min_class_size, "attributes": result}
