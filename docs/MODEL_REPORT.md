# Model comparison – Census Adult Income

Dataset SHA-256: `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`
Code commit: `47b1bc02c452247b452caa4d141af78956a39461`

The winner is selected by validation F1; the test set is used only once.

| Model | Validation accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| logistic_regression | 0.850 | 0.746 | 0.600 | 0.665 |
| random_forest | 0.864 | 0.789 | 0.618 | 0.693 |

Selected: **random_forest**

## Final held-out test

- Accuracy: 0.863
- Precision: 0.776
- Recall: 0.634
- F1-score: 0.698
- Confusion matrix (rows/cols <=50k, >50k): [[4252, 275], [549, 952]]

## Limitations

Historical data and potentially biased features; prototype only, not for individual decisions.
