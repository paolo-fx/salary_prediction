"""F1 and related metrics for positive label >50k."""
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from salary_prediction.commons.constants import NEGATIVE, POSITIVE


def evaluate_model(pipeline, x, y) -> dict:
    predictions = pipeline.predict(x)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, pos_label=POSITIVE, zero_division=0)),
        "recall": float(recall_score(y, predictions, pos_label=POSITIVE, zero_division=0)),
        "f1": float(f1_score(y, predictions, pos_label=POSITIVE, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[NEGATIVE, POSITIVE]).tolist(),
    }
