# Subgroup audit

3-fold stratified out-of-fold predictions on training data

Training rows: 24111. Model: random_forest. Seed: 42.

## sex

| Group | N | Positive rate | TPR | FPR | F1 |
|---|---:|---:|---:|---:|---:|
| female | 7817 | 7.5% | 52.3% | 1.8% | 62.7% |
| male | 16294 | 26.1% | 63.6% | 8.9% | 69.5% |

Suppressed small groups: 0.
Maximum eligible-group gaps:

- positive_prediction_rate: 18.5%
- true_positive_rate: 11.3%
- false_positive_rate: 7.0%
- f1: 6.8%

## race

| Group | N | Positive rate | TPR | FPR | F1 |
|---|---:|---:|---:|---:|---:|
| amer-indian-eskimo | 223 | 7.6% | 50.0% | 1.5% | 62.2% |
| asian-pac-islander | 720 | 25.6% | 66.7% | 9.0% | 70.6% |
| black | 2222 | 8.3% | 51.4% | 2.0% | 62.4% |
| other | 184 | 7.6% | n/a | n/a | n/a |
| white | 20762 | 21.4% | 62.4% | 6.7% | 68.9% |

Suppressed small groups: 0.
Maximum eligible-group gaps:

- positive_prediction_rate: 17.9%
- true_positive_rate: 16.7%
- false_positive_rate: 7.4%
- f1: 8.4%

## Limitations

- Fixed baseline configuration, not the exact registered artifact.
- Historical census labels may encode structural inequalities.
- Descriptive unweighted group gaps; not causal or legal findings.
- No held-out test data, no model selection, no promotion.
- Not suitable for individual employment or compensation decisions.
