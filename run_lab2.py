"""Lab 2 entry point: uv run python run_lab2.py --help"""
import argparse
from salary_prediction.job.orchestration import train_full_experiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UCI Adult MLOps training workflow")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5050")
    parser.add_argument("--skip-mlflow", action="store_true", help="Offline smoke run only; not full deliverable")
    parser.add_argument("--skip-registration", action="store_true")
    args = parser.parse_args()
    report = train_full_experiment(tracking_uri=args.tracking_uri,
                                   use_mlflow=not args.skip_mlflow,
                                   register=not args.skip_registration)
    print("WINNER:", report["winner"])
    print("HELD-OUT TEST METRICS:", report["test_metrics_winner_only"])
    if report.get("registered_model"):
        print("MODEL REGISTERED:", report["registered_model"])
    elif report.get("registration_error"):
        print("MODEL REGISTRATION FAILED:", report["registration_error"])
    print("REPORT: outputs/MODEL_REPORT.md")
