import pandas as pd
import pytest

from salary_prediction.job.fairness import subgroup_report


def test_group_rates_and_gaps():
    x = pd.DataFrame({"sex": ["a"] * 4 + ["b"] * 4})
    y = [">50k", ">50k", "<=50k", "<=50k"] * 2
    p = [">50k", ">50k", "<=50k", "<=50k",
         "<=50k", "<=50k", ">50k", ">50k"]
    r = subgroup_report(x, y, p, ("sex",), 1, 1)["attributes"]["sex"]
    assert r["groups"][0]["true_positive_rate"] == 1
    assert r["groups"][1]["true_positive_rate"] == 0
    assert r["max_gap"]["false_positive_rate"] == 1


def test_small_groups_suppressed():
    x = pd.DataFrame({"sex": ["a", "a", "b"]})
    y = [">50k", "<=50k", ">50k"]
    r = subgroup_report(x, y, y, ("sex",), 2, 1)["attributes"]["sex"]
    assert r["suppressed_groups"] == 1
    assert r["suppressed_rows"] == 1
    assert len(r["groups"]) == 1
    assert r["max_gap"]["f1"] is None


def test_insufficient_class_support():
    x = pd.DataFrame({"sex": ["a", "a"]})
    y = [">50k"] * 2
    r = subgroup_report(x, y, y, ("sex",), 1, 1)["attributes"]["sex"]["groups"][0]
    assert not r["eligible"]
    assert r["true_positive_rate"] is None
    assert r["false_positive_rate"] is None


def test_mismatched_lengths_and_invalid_labels():
    x = pd.DataFrame({"sex": ["a"]})
    with pytest.raises(ValueError):
        subgroup_report(x, [], [], ("sex",), 1, 1)
    with pytest.raises(ValueError):
        subgroup_report(x, ["unknown"], [">50k"], ("sex",), 1, 1)


def test_nondefault_indices_are_aligned_positionally():
    x = pd.DataFrame({"sex": ["a", "a"]}, index=[10, 30])
    y = pd.Series([">50k", "<=50k"], index=[10, 30])
    r = subgroup_report(x, y, y, ("sex",), 1, 1)["attributes"]["sex"]["groups"][0]
    assert r["accuracy"] == 1
