"""Build preprocessing + estimators as reusable sklearn pipelines."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from salary_prediction.commons.constants import NUMERIC, CATEGORICAL, SEED


def make_pipeline(model_name: str, seed: int = SEED) -> Pipeline:
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    if model_name == "logistic_regression":
        estimator = LogisticRegression(max_iter=1500, solver="liblinear", random_state=seed)
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                           random_state=seed, n_jobs=-1)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("preprocessing", preprocess), ("classifier", estimator)])
