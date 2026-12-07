"""Verify the live candidate's lineage and validation metrics before staging."""
import math

from salary_prediction.job.quality_gate import METRICS, evaluate_gate


def _matches_artifact(candidate, expected_model):
    """MLflow may omit model_id; require an exact logged-model source URI."""
    explicit_id = getattr(candidate, "model_id", None)
    source = getattr(candidate, "source", None)
    return (expected_model.startswith("m-")
            and source == f"models:/{expected_model}"
            and (explicit_id is None or explicit_id == expected_model))


def verify_candidate(client, report, policy):
    gate = evaluate_gate(report, policy)
    if not gate["passed"]:
        raise ValueError("Validation quality gate failed")
    registered = report["registered_model"]
    name, version = registered["name"], str(registered["version"])
    if name != "CensusAdultIncomeClassifier" or not version.isdecimal():
        raise ValueError("Unexpected registry target")
    candidate = client.get_model_version_by_alias(name, "candidate")
    if str(candidate.version) != version or candidate.status != "READY":
        raise ValueError("Candidate alias or readiness does not match report")
    expected_model = report["winning_model_uri"].removeprefix("models:/")
    if not _matches_artifact(candidate, expected_model):
        raise ValueError("Registered artifact ID differs from report")
    logged = client.get_logged_model(expected_model)
    run_id = report["winning_run_id"]
    if logged.model_id != expected_model or logged.source_run_id != run_id or candidate.run_id != run_id:
        raise ValueError("Registered model lineage differs from report")
    meta = report["metadata"]
    expected_params = {"raw_sha256": meta["dataset_sha256"], "seed": str(meta["seed"]),
                       "train_size": str(meta["train_size"]), "test_size": str(meta["test_size"]),
                       "validation_size": str(meta["validation_size"])}

    def verify_run(run_id, name, phase):
        run = client.get_run(run_id)
        if run.info.status != "FINISHED":
            raise ValueError("Run not finished")
        tags = {"phase": phase, "model": name, "dataset": meta["dataset_name"],
                "code_commit": meta["git_commit"]}
        for key, value in tags.items():
            if run.data.tags.get(key) != value:
                raise ValueError("Run tag mismatch: " + key)
        for key, value in expected_params.items():
            if run.data.params.get(key) != value:
                raise ValueError("Run parameter mismatch: " + key)
        return run

    final = verify_run(run_id, report["winner"], "final_test")
    for model_name, item in report["candidate_results"].items():
        validation = verify_run(item["validation_run_id"], model_name, "validation")
        for metric in METRICS:
            value = validation.data.metrics.get(metric)
            if value is None or not math.isclose(value, item["validation"][metric], abs_tol=1e-8):
                raise ValueError("Live validation metric mismatch: " + metric)
        if model_name == report["winner"]:
            classifier = {k: v for k, v in validation.data.params.items()
                          if k.startswith("classifier__")}
            final_classifier = {k: v for k, v in final.data.params.items()
                                if k.startswith("classifier__")}
            if not classifier or classifier != final_classifier:
                raise ValueError("Final model hyperparameters differ from validation")
    return {"name": name, "version": version, "model_id": expected_model,
            "run_id": run_id, "quality_gate": gate["policy"]}


def set_staging_alias(client, verified):
    name, version = verified["name"], verified["version"]
    current = client.get_model_version_by_alias(name, "candidate")
    if (str(current.version) != version or current.status != "READY"
            or not _matches_artifact(current, verified["model_id"])
            or current.run_id != verified["run_id"]):
        raise ValueError("Candidate changed since verification")
    client.set_registered_model_alias(name, "staging", version)
    if str(client.get_model_version_by_alias(name, "staging").version) != version:
        raise RuntimeError("Staging alias confirmation failed")
