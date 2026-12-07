# Staging and tuning

## Controlled local registry verification

Run against the existing local MLflow server and original report:

```powershell
uv run python run_staging.py
```

This checks validation thresholds, registered model ID, source run,
dataset hash, Git commit, seed, split sizes, live validation metrics,
and final model hyperparameter consistency. It downloads the exact
registered pipeline from the trusted local registry and performs a
fictional-record prediction. Default mode does not modify aliases.

If the checks pass and you explicitly want a classroom staging label:

```powershell
uv run python run_staging.py --apply
```

This sets only the staging alias, after rechecking the candidate.
It is not a deployed staging environment or a production approval.
The operation assumes a single local registry operator; it is not an
atomic multi-user release transaction. No production alias is created.
Subgroup disparities require further investigation before real deployment.

## Training-only tuning

```powershell
uv run python run_tuning.py
```

Grid search uses three stratified inner folds within the original fit
partition. It compares regularization and class weighting for logistic
regression, and depth, leaf size and class weighting for random forest.
The selected configuration is evaluated on the original internal validation
partition and compared to a refitted baseline. That validation partition
has been inspected before; it is not a fresh independent evaluation.
The original held-out test set is not read. No baseline artifact, registry
alias or original test result is changed. Results go to outputs/tuning/report.json.
An improved validation score does not establish improved test performance.
