"""Fail-closed validation gate; does not use held-out test metrics."""
import math
import re


METRICS = ("accuracy", "precision", "recall", "f1")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def evaluate_gate(report: dict, policy: dict) -> dict:
    checks = []

    def check(name, passed, actual=None, expected=None):
        checks.append({"name": name, "passed": bool(passed),
                       "actual": actual, "expected": expected})

    limits = policy["minimum_validation_metrics"]
    if set(limits) != set(METRICS) or not all(_number(v) for v in limits.values()):
        raise ValueError("Invalid metric thresholds")
    min_rows = policy["minimum_validation_rows"]
    if type(min_rows) is not int or min_rows < 1:
        raise ValueError("Invalid minimum validation rows")
    metadata = report.get("metadata", {})
    candidates = report.get("candidate_results", {})
    winner = report.get("winner")
    check("selection_metric", report.get("selection_metric") == "validation_f1")
    check("two_compared_models", len(candidates) >= 2, len(candidates), 2)
    scores = {name: item.get("validation", {}).get("f1")
              for name, item in candidates.items()}
    ranked = bool(scores) and all(_number(v) for v in scores.values())
    check("winner_by_validation_f1", ranked and winner in scores
          and scores[winner] == max(scores.values()), winner)
    selected = candidates.get(winner, {}).get("validation", {})
    for metric in METRICS:
        value = selected.get(metric)
        check("validation_" + metric, _number(value) and value >= limits[metric],
              value, limits[metric])
    n = metadata.get("validation_size")
    check("validation_size", type(n) is int and n >= min_rows, n, min_rows)
    matrix = selected.get("confusion_matrix")
    valid_matrix = (isinstance(matrix, list) and len(matrix) == 2 and
                    all(isinstance(row, list) and len(row) == 2 and
                        all(type(v) is int and v >= 0 for v in row) for row in matrix))
    if valid_matrix:
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        total = tn + fp + fn + tp
        calculated = {
            "accuracy": (tn + tp) / total if total else 0,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        }
        consistent = total == n and all(_number(selected.get(k)) and
                          math.isclose(selected[k], v, abs_tol=1e-8)
                          for k, v in calculated.items())
    else:
        consistent = False
    check("validation_confusion_matrix_consistency", consistent)
    for key, pattern in (("dataset_sha256", r"[0-9a-f]{64}"),
                         ("git_commit", r"[0-9a-f]{40}")):
        val = metadata.get(key)
        check(key, isinstance(val, str) and re.fullmatch(pattern, val) is not None, val)
    check("seed", type(metadata.get("seed")) is int, metadata.get("seed"))
    return {"policy": policy.get("policy", "unnamed"), "winner": winner,
            "passed": all(item["passed"] for item in checks), "checks": checks,
            "scope": "validation report only; no registry mutation or production approval"}
