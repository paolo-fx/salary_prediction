"""Local registry verification and optional educational staging alias."""
import argparse
import json
from pathlib import Path

import mlflow
import mlflow.sklearn

from run_api_benchmark import RECORD
from salary_prediction.job.inference import predict_records
from salary_prediction.job.staging import verify_candidate, set_staging_alias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("outputs/lab2_results.json"))
    parser.add_argument("--policy", type=Path, default=Path("confs/quality_gate.json"))
    parser.add_argument("--apply", action="store_true", help="Set staging alias after checks")
    args = parser.parse_args()
    mlflow.set_tracking_uri("http://127.0.0.1:5050")
    client = mlflow.MlflowClient()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    result = verify_candidate(client, report, policy)
    uri = f'models:/{result["name"]}/{result["version"]}'
    # Only load from this trusted local classroom registry.
    pipeline = mlflow.sklearn.load_model(uri)
    prediction = predict_records(pipeline, [RECORD], result["version"])[0]
    if prediction["label"] not in ("<=50k", ">50k") or not 0 <= prediction["probability_above_50k"] <= 1:
        raise ValueError("Registered artifact smoke test failed")
    result["artifact_smoke_test"] = "passed"
    result["staging_alias_applied"] = False
    if args.apply:
        set_staging_alias(client, result)
        result["staging_alias_applied"] = True
    result["scope"] = "educational registry alias, not a deployed environment or production approval"
    path = Path("outputs/staging_report.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
