"""Stratified reproducible train/test and internal validation splits."""
from sklearn.model_selection import train_test_split
from salary_prediction.commons.constants import TARGET, SEED


def split_train_test(df, test_size: float = 0.20, seed: int = SEED):
    if not 0 < float(test_size) < 1:
        raise ValueError("test_size must be between 0 and 1")
    features = df.drop(columns=[TARGET])
    labels = df[TARGET]
    return train_test_split(features, labels, test_size=test_size,
                            random_state=seed, stratify=labels)


def split_train_validation(x_train, y_train, seed: int = SEED, validation_size: float = .25):
    return train_test_split(x_train, y_train, test_size=validation_size,
                            random_state=seed, stratify=y_train)
