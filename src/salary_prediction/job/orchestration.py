"""Reproducible ML training workflow with experiment tracking and model registration."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd

from salary_prediction.commons.constants import FEATURES, TARGET, POSITIVE
from salary_prediction.commons.utils import git_commit, project_root, sha256_file, write_json
from salary_prediction.io.config_loader import load_dataset_catalog
from salary_prediction.io.data_loader import download_adult, load_adult
from salary_prediction.job.preprocessing import clean_adult, validate_adult
from salary_prediction.job.splitting import split_train_test, split_train_validation
from salary_prediction.job.training import make_pipeline
from salary_prediction.job.evaluation import evaluate_model


def summarize_data(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict:
    from salary_prediction.commons.constants import NUMERIC, CATEGORICAL
    return {
        "raw_rows": len(raw),
        "cleaned_rows": len(cleaned),
        "dropped_rows": len(raw) - len(cleaned),
        "duplicate_rows_in_raw": int(raw.duplicated().sum()),
        "raw_missing_by_column": raw.isna().sum().astype(int).to_dict(),
        "salary_balance": cleaned[TARGET].value_counts(normalize=True).round(4).to_dict(),
        "categorical_cardinality": {c: int(cleaned[c].nunique()) for c in CATEGORICAL},
        "numerical_quantiles": cleaned[NUMERIC].quantile([.01, .5, .99]).to_dict(),
    }


def prepare_data(project: Path, config) -> tuple[pd.DataFrame, str, dict]:
    c = config.datasets.adult
    raw_path = project / c.raw_path
    download_adult(raw_path, str(c.get("source_url", "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data")))
    source_hash = sha256_file(raw_path)
    raw = load_adult(raw_path)
    cleaned = validate_adult(clean_adult(raw))
    quality = summarize_data(raw, cleaned)
    target_parquet = project / c.processed_path
    target_parquet.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(target_parquet, index=False)
    from deltalake import write_deltalake
    delta_path = project / c.delta_path
    write_deltalake(str(delta_path), cleaned, mode="overwrite")
    return cleaned, source_hash, quality


def _log_run(mlflow, pipeline, *, phase: str, model_name: str, metrics: dict,
             metadata: dict, model_params: dict):
    mlflow.set_tags({"phase": phase, "model": model_name, "dataset": metadata["dataset_name"],
                     "code_commit": metadata["git_commit"]})
    mlflow.log_params({"seed": metadata["seed"], "raw_sha256": metadata["dataset_sha256"],
                       "train_size": metadata["train_size"], "test_size": metadata["test_size"],
                       "one_hot_unknown": "ignore", "scaling": "standard", **model_params})
    mlflow.log_params({
        f"classifier__{key}": str(value)
        for key, value in pipeline.named_steps["classifier"].get_params(deep=False).items()
    })
    mlflow.log_param("validation_size", metadata["validation_size"])
    mlflow.log_params({
        f"classifier__{key}": str(value)
        for key, value in pipeline.named_steps["classifier"].get_params(deep=False).items()
    })
    mlflow.log_param("validation_size", metadata["validation_size"])
    mlflow.log_metrics({key: value for key, value in metrics.items() if isinstance(value, float)})
    mlflow.log_dict({"confusion_matrix": metrics["confusion_matrix"],
                     "labels": ["<=50k", ">50k"]}, "metrics_details.json")
    info = mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="pipeline",
        skops_trusted_types=["sklearn.tree._tree.Tree"] if model_name == "random_forest" else None,
    )
    return info


def train_full_experiment(project: Path | None = None, tracking_uri: str | None = None,
                          register: bool = True, use_mlflow: bool = True) -> dict:
    project = Path(project or project_root()).resolve()
    catalog = load_dataset_catalog(project / "confs" / "data_catalog.yaml")
    cfg = catalog.datasets.adult
    cleaned, raw_sha, quality = prepare_data(project, catalog)
    x_train, x_test, y_train, y_test = split_train_test(cleaned, float(cfg.test_size), int(cfg.random_seed))
    # Store fixed splits as inspectable, reproducible Parquet artifacts.
    split_dir = project / "data" / "processed"
    split_dir.mkdir(parents=True, exist_ok=True)
    x_train.assign(**{TARGET: y_train}).to_parquet(split_dir / "train.parquet", index=False)
    x_test.assign(**{TARGET: y_test}).to_parquet(split_dir / "test.parquet", index=False)
    x_fit, x_val, y_fit, y_val = split_train_validation(x_train, y_train, int(cfg.random_seed))
    metadata = {
        "dataset_name": str(cfg.name), "dataset_sha256": raw_sha,
        "git_commit": git_commit(project), "seed": int(cfg.random_seed),
        "train_size": len(x_train), "test_size": len(x_test),
        "validation_size": len(x_val), "features": FEATURES,
    }
    mlflow = None
    if use_mlflow:
        import mlflow
        import mlflow.sklearn
        mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
        mlflow.set_experiment("census-adult-income")
    results = {}
    for name in ("logistic_regression", "random_forest"):
        model = make_pipeline(name, int(cfg.random_seed))
        model.fit(x_fit, y_fit)
        metrics = evaluate_model(model, x_val, y_val)
        results[name] = {"validation": metrics}
        if mlflow:
            with mlflow.start_run(run_name=f"validation-{name}") as run:
                _log_run(mlflow, model, phase="validation", model_name=name, metrics=metrics,
                         metadata=metadata, model_params={"estimator": name})
                results[name]["validation_run_id"] = run.info.run_id

    best = max(results, key=lambda n: (results[n]["validation"]["f1"], n))
    # The test set is touched only after selecting the winner using validation F1.
    final_model = make_pipeline(best, int(cfg.random_seed))
    final_model.fit(x_train, y_train)
    final_metrics = evaluate_model(final_model, x_test, y_test)
    out = project / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, out / "winner_pipeline.joblib")
    report = {
        "winner": best, "selection_metric": "validation_f1", "metadata": metadata,
        "candidate_results": results, "test_metrics_winner_only": final_metrics,
        "model_alias": "candidate", "quality": quality,
        "limitations": ["Census Adult is historical data", "Sensitive attributes may encode bias",
                        "Model is a classroom prototype; not for employment or salary decisions"],
    }
    if mlflow:
        with mlflow.start_run(run_name=f"final-{best}") as run:
            info = _log_run(mlflow, final_model, phase="final_test", model_name=best,
                            metrics=final_metrics, metadata=metadata, model_params={"estimator": best})
            report["winning_run_id"] = run.info.run_id
            report["winning_model_uri"] = info.model_uri
            if register:
                try:
                    registered = mlflow.register_model(model_uri=info.model_uri, name="CensusAdultIncomeClassifier")
                    client = mlflow.MlflowClient()
                    client.set_registered_model_alias("CensusAdultIncomeClassifier", "candidate", registered.version)
                    report["registered_model"] = {"name": registered.name,
                                                   "version": registered.version, "alias": "candidate"}
                except Exception as exc:
                    report["registration_error"] = str(exc)
                    # No false success claim; registration can be retried in MLflow UI.
    write_json(out / "lab2_results.json", report)
    write_json(out / "data_quality.json", quality)
    comparison = pd.DataFrame([
        {"model": name, **r["validation"]} for name, r in results.items()
    ])
    comparison.to_csv(out / "model_comparison.csv", index=False)
    md = ["# Model comparison – Census Adult Income", "",
          f"Dataset SHA-256: `{raw_sha}`", f"Code commit: `{metadata['git_commit']}`", "",
          "The winner is selected by validation F1; the test set is used only once.", "",
          "| Model | Validation accuracy | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"]
    for name, r in results.items():
        m = r["validation"]
        md.append(f"| {name} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
    md.extend(["", f"Selected: **{best}**", "", "## Final held-out test", "",
               f"- Accuracy: {final_metrics['accuracy']:.3f}",
               f"- Precision: {final_metrics['precision']:.3f}",
               f"- Recall: {final_metrics['recall']:.3f}",
               f"- F1-score: {final_metrics['f1']:.3f}",
               f"- Confusion matrix (rows/cols <=50k, >50k): {final_metrics['confusion_matrix']}",
               "", "## Limitations", "",
               "Historical data and potentially biased features; prototype only, not for individual decisions."])
    (out / "MODEL_REPORT.md").write_text("\n".join(md)+"\n", encoding="utf-8")
    return report
