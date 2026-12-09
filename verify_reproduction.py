"""Compare freshly generated results with the published baseline."""
import json
import math
from pathlib import Path

from salary_prediction.job.quality_gate import METRICS


def verify(reference, actual):
    for key in ("dataset_sha256", "seed", "train_size", "test_size", "validation_size"):
        if reference["metadata"][key] != actual["metadata"][key]:
            raise ValueError(f"Metadata differs: {key}")
    if reference["winner"] != actual["winner"]:
        raise ValueError("Winner differs")
    if set(reference["candidate_results"]) != set(actual["candidate_results"]):
        raise ValueError("Candidates differ")

    def compare(expected, observed):
        if expected["confusion_matrix"] != observed["confusion_matrix"]:
            raise ValueError("Confusion matrix differs")
        for key in METRICS:
            if not math.isclose(expected[key], observed[key], rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Metric differs: {key}")

    for name in reference["candidate_results"]:
        compare(reference["candidate_results"][name]["validation"],
                actual["candidate_results"][name]["validation"])
    compare(reference["test_metrics_winner_only"], actual["test_metrics_winner_only"])


if __name__ == "__main__":
    reference = json.loads(Path("docs/lab2_results.json").read_text(encoding="utf-8"))
    actual = json.loads(Path("outputs/lab2_results.json").read_text(encoding="utf-8"))
    verify(reference, actual)
    print("REPRODUCTION PASS: dataset, splits, winner and all validation/test metrics match.")
