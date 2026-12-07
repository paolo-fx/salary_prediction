# Exploration and preprocessing assumptions

The notebook computes numerical distributions (including 1st/50th/99th percentiles), categorical cardinality, class balance, missing values, duplicates, and possible extreme numeric values.

- `?` denotes missing data and is converted to NA.
- Missing rows are removed for the baseline experiment.
- Leading/trailing whitespace is trimmed and text is lowercased.
- Target labels are normalized to `<=50k` and `>50k`, including Adult test-style trailing periods.
- Duplicate rows are removed **before** splitting.
- Unrecognized target labels raise an error; invalid values are never silently saved.
- All required columns are checked with Pandera prior to writing Parquet or Delta.
- The split is stratified with seed 42; preprocessing is fitted only on training records.

**Interpretation caution:** This dataset is historical; capital gain/loss and age may have long-tailed distributions. The class balance and missing counts must be read from `outputs/data_quality.json` after execution, not assumed in advance.
