# Fairness diagnostics and API benchmarking

This audit is a descriptive assessment of the fixed baseline model
configuration using 3-fold out-of-fold predictions on the saved training
dataset. It is not a measurement of the exact registered model artifact.
It neither selects hyperparameters nor touches the held-out test set.

Run locally:

```powershell
uv run python run_fairness_audit.py
uv run python run_api_benchmark.py --requests 30
```

The audit writes outputs/fairness/AUDIT.md and report.json.
It reports positive prediction rate, true-positive rate, false-positive rate,
accuracy and F1 by sex and race. Groups below 100 records are suppressed.
Error-rate comparisons also require at least 20 positive and negative
examples. Gaps are descriptive percentage-point differences, not statistical
or legal conclusions. Survey weights are not applied. The model uses
sensitive features from a historical public dataset and is unsuitable for
individual hiring, compensation or other consequential decisions.

The API benchmark reports sequential loopback HTTP latency after an excluded
warm-up request, using a fictional record. Start the Docker service on port
8001 first. This is not a throughput or concurrent load test.
The benchmark aborts on errors rather than silently discarding failed requests.

No production promotion is performed.
