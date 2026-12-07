import json
from pathlib import Path

import pytest

from salary_prediction.job.quality_gate import evaluate_gate


@pytest.fixture
def inputs():
    root = Path(__file__).resolve().parents[2]
    return (json.loads((root / "docs/lab2_results.json").read_text(encoding="utf-8")),
            json.loads((root / "confs/quality_gate.json").read_text(encoding="utf-8")))


def test_reference_report_passes(inputs):
    report, policy = inputs
    assert evaluate_gate(report, policy)["passed"]


def test_stricter_policy_blocks_model(inputs):
    report, policy = inputs
    policy["minimum_validation_metrics"]["f1"] = 0.99
    assert not evaluate_gate(report, policy)["passed"]


def test_invalid_metric_and_missing_traceability_block(inputs):
    report, policy = inputs
    report["candidate_results"][report["winner"]]["validation"]["f1"] = float("nan")
    del report["metadata"]["dataset_sha256"]
    assert not evaluate_gate(report, policy)["passed"]


def test_wrong_winner_or_inconsistent_matrix_blocks(inputs):
    report, policy = inputs
    report["winner"] = "logistic_regression"
    assert not evaluate_gate(report, policy)["passed"]
    report["winner"] = "random_forest"
    report["candidate_results"][report["winner"]]["validation"]["confusion_matrix"][0][0] += 1
    assert not evaluate_gate(report, policy)["passed"]


def test_gate_does_not_read_held_out_test(inputs):
    report, policy = inputs
    del report["test_metrics_winner_only"]
    assert evaluate_gate(report, policy)["passed"]


def test_invalid_policy_rejected(inputs):
    report, policy = inputs
    policy["minimum_validation_metrics"]["recall"] = -1
    with pytest.raises(ValueError):
        evaluate_gate(report, policy)
