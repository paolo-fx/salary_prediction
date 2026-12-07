"""Audit the fixed baseline using out-of-fold predictions on training only."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from salary_prediction.commons.constants import FEATURES, TARGET
from salary_prediction.commons.utils import sha256_file, git_commit
from salary_prediction.job.fairness import subgroup_report
from salary_prediction.job.training import make_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--baseline", type=Path, default=Path("docs/lab2_results.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/fairness"))
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    data = pd.read_parquet(args.train)
    if len(data) != baseline["metadata"]["train_size"]:
        raise ValueError("Training size differs from the baseline report")
    if set(data.columns) != set(FEATURES + [TARGET]):
        raise ValueError("Unexpected training columns")
    seed = int(baseline["metadata"]["seed"])
    name = baseline["winner"]
    x, y = data[FEATURES], data[TARGET]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    predictions = cross_val_predict(make_pipeline(name, seed), x, y, cv=folds, n_jobs=1)
    report = subgroup_report(x, y, predictions)
    report["model"] = name
    report["method"] = "3-fold stratified out-of-fold predictions on training data"
    report["training_sha256"] = sha256_file(args.train)
    report["code_commit"] = git_commit()
    report["seed"] = seed
    report["limitations"] = [
        "Fixed baseline configuration, not the exact registered artifact.",
        "Historical census labels may encode structural inequalities.",
        "Descriptive unweighted group gaps; not causal or legal findings.",
        "No held-out test data, no model selection, no promotion.",
        "Not suitable for individual employment or compensation decisions.",
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Subgroup audit", "", report["method"], "",
             f"Training rows: {len(data)}. Model: {name}. Seed: {seed}.", ""]
    def fmt(v):
        return "n/a" if v is None else f"{v:.1%}"
    for attribute, result in report["attributes"].items():
        lines.extend([f"## {attribute}", "",
                      "| Group | N | Positive rate | TPR | FPR | F1 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for row in result["groups"]:
            lines.append("| " + " | ".join([row["group"], str(row["rows"]),
                         *[fmt(row[k]) for k in ("positive_prediction_rate",
                          "true_positive_rate", "false_positive_rate", "f1")]]) + " |")
        lines.extend(["", f'Suppressed small groups: {result["suppressed_groups"]}.',
                      "Maximum eligible-group gaps:", ""])
        for metric, value in result["max_gap"].items():
            lines.append(f"- {metric}: {fmt(value)}")
        lines.append("")
    lines.extend(["## Limitations", "", *["- " + item for item in report["limitations"]]])
    (args.output / "AUDIT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
