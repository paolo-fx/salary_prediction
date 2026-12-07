# Quality gate

The policy in confs/quality_gate.json checks validation accuracy >= 0.80,
precision >= 0.70, recall >= 0.55 and F1 >= 0.65. It also checks that the
winner maximizes validation F1, that the confusion matrix and reported scores
agree, that at least 100 validation records exist and that data and code
identifiers are recorded.

These illustrative thresholds were chosen after the original lab results were
known. Passing them is a retrospective educational demonstration, not an
independent model certification or a fairness assessment.

Run against the local training report:

```powershell
uv run python run_quality_gate.py
```

A failed check exits with code 1. GitHub Actions also checks the historical
published report in docs/lab2_results.json, and uploads its JSON gate result.
This CI check does not train a fresh model, verify a live registry or change
an alias. Branch protection and deployment automation are not configured here.
A future promotion workflow must verify the live MLflow candidate, its
validation run and model artifact, and require staging smoke tests. No
production promotion is authorized by this gate.
