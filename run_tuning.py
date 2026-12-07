"""Training-only hyperparameter experiment; never replaces the baseline."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from salary_prediction.commons.constants import FEATURES, TARGET, POSITIVE
from salary_prediction.commons.utils import git_commit, sha256_file
from salary_prediction.job.splitting import split_train_validation
from salary_prediction.job.training import make_pipeline
from salary_prediction.job.evaluation import evaluate_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--output", type=Path, default=Path("outputs/tuning"))
    args = parser.parse_args()
    baseline = json.loads(Path("docs/lab2_results.json").read_text(encoding="utf-8"))
    data = pd.read_parquet(args.train)
    if len(data) != baseline["metadata"]["train_size"] or set(data.columns) != set(FEATURES + [TARGET]):
        raise ValueError("Unexpected baseline training data")
    seed = baseline["metadata"]["seed"]
    x_fit, x_val, y_fit, y_val = split_train_validation(data[FEATURES], data[TARGET], seed)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    scorer = make_scorer(f1_score, pos_label=POSITIVE, zero_division=0)
    grids = {
        "logistic_regression": {"classifier__C": [0.1, 1.0, 10.0],
                                "classifier__class_weight": [None, "balanced"]},
        "random_forest": {"classifier__max_depth": [None, 16],
                          "classifier__min_samples_leaf": [2, 5],
                          "classifier__class_weight": [None, "balanced"]},
    }
    searches = {}
    models = {}
    for name, grid in grids.items():
        search = GridSearchCV(make_pipeline(name, seed), grid, scoring=scorer,
                              cv=cv, n_jobs=1, refit=True, error_score="raise")
        search.fit(x_fit, y_fit)
        searches[name] = {"best_params": search.best_params_,
                          "best_cv_f1": float(search.best_score_),
                          "cv_candidates": len(search.cv_results_["params"])}
        models[name] = search.best_estimator_
        print(name, searches[name], flush=True)
    winner = max(searches, key=lambda n: (searches[n]["best_cv_f1"], n))
    reference = make_pipeline(baseline["winner"], seed).fit(x_fit, y_fit)
    tuned_metrics = evaluate_model(models[winner], x_val, y_val)
    baseline_metrics = evaluate_model(reference, x_val, y_val)
    result = {"selected_by": "inner 3-fold CV F1", "winner": winner,
              "seed": seed, "fit_rows": len(x_fit), "validation_rows": len(x_val),
              "train_sha256": sha256_file(args.train), "code_commit": git_commit(),
              "searches": searches, "tuned_validation": tuned_metrics,
              "baseline_validation": baseline_metrics,
              "validation_f1_difference": tuned_metrics["f1"] - baseline_metrics["f1"],
              "scope": "exploratory training-only tuning; original validation previously inspected; no held-out test, no registry mutation"}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
