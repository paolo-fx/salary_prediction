"""Adult Census Income column and feature definitions."""

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "salary",
]
TARGET = "salary"
POSITIVE = ">50k"
NEGATIVE = "<=50k"
NUMERIC = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = [c for c in COLUMNS if c not in NUMERIC + [TARGET]]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42
