"""Sequential local HTTP smoke benchmark using one fictional record."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np


RECORD = {"age": 42, "workclass": "Private", "fnlwgt": 150000,
          "education": "Bachelors", "education_num": 13,
          "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
          "relationship": "Husband", "race": "White", "sex": "Male",
          "capital_gain": 0, "capital_loss": 0, "hours_per_week": 45,
          "native_country": "United-States"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("outputs/api_benchmark.json"))
    args = parser.parse_args()
    if not 1 <= args.requests <= 1000:
        raise ValueError("requests must be between 1 and 1000")
    payload = json.dumps({"records": [RECORD]}).encode()
    def request():
        start = perf_counter()
        req = Request(args.url.rstrip("/") + "/predict", data=payload,
                      headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=30) as response:
            result = json.load(response)["predictions"][0]
            if result["label"] not in ("<=50k", ">50k"):
                raise ValueError("Unexpected prediction")
            if not 0 <= result["probability_above_50k"] <= 1:
                raise ValueError("Invalid probability")
        return (perf_counter()-start)*1000, result["model_version"]
    warmup_ms, version = request()
    durations = []
    for _ in range(args.requests):
        elapsed, current_version = request()
        if current_version != version:
            raise RuntimeError("Model version changed during benchmark")
        durations.append(elapsed)
    report = {"requests": len(durations), "errors": 0, "model_version": version,
              "warmup_ms": round(warmup_ms, 3),
              "median_ms": round(median(durations), 3),
              "p95_ms": round(float(np.percentile(durations, 95)), 3),
              "max_ms": round(max(durations), 3),
              "scope": "sequential loopback HTTP; one fictional record; not a load test"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
