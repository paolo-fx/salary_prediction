"""Deterministic cleaning and Pandera-based schema validation."""
import pandas as pd
from salary_prediction.commons.constants import COLUMNS, NUMERIC, CATEGORICAL, TARGET, POSITIVE, NEGATIVE


def normalize_salary(value) -> str | None:
    if pd.isna(value):
        return None
    label = str(value).strip().lower().rstrip(".")
    if label in {POSITIVE, NEGATIVE}:
        return label
    raise ValueError(f"Unexpected salary label: {value!r}")


def clean_adult(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    data = raw[COLUMNS].copy()
    for col in CATEGORICAL:
        data[col] = data[col].astype("string").str.strip().str.lower()
        data[col] = data[col].replace({"?": pd.NA, "": pd.NA, "nan": pd.NA})
    data[TARGET] = data[TARGET].apply(normalize_salary)
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=COLUMNS).drop_duplicates().reset_index(drop=True)
    for col in NUMERIC:
        data[col] = data[col].astype("int64")
    if data.empty:
        raise ValueError("No valid records remain after cleaning")
    return data


def validate_adult(cleaned: pd.DataFrame) -> pd.DataFrame:
    try:
        import pandera.pandas as pa
    except ImportError as exc:
        raise RuntimeError("Pandera is required: uv add 'pandera[pandas]'") from exc
    from salary_prediction.commons.constants import FEATURES
    numeric_rules = {col: pa.Column(int, checks=pa.Check.ge(0), nullable=False) for col in NUMERIC}
    text_rules = {col: pa.Column(str, checks=pa.Check.str_length(min_value=1), nullable=False) for col in CATEGORICAL}
    schema = pa.DataFrameSchema({
        **numeric_rules, **text_rules,
        TARGET: pa.Column(str, checks=pa.Check.isin([POSITIVE, NEGATIVE]), nullable=False),
    }, strict=True, coerce=True)
    validated = schema.validate(cleaned, lazy=False)
    if len(FEATURES) != 14:
        raise AssertionError("Expected 14 features")
    return validated
