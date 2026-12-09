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

## Conclusions de l'exploration (section 9 du sujet)

- **Distributions numériques :** âge médian 37 ans (P1 = 17, P99 = 72), durée de travail médiane 40 h/semaine (P1 = 10, P99 = 80). Le poids statistique fnlwgt est fortement dispersé (P1 ≈ 27 156, P99 ≈ 511 205).
- **Cardinalité :** 41 pays d'origine, 16 niveaux d'éducation, 14 professions, 7 catégories de travail et 7 situations matrimoniales ; le one-hot encoding est préférable à une numérotation arbitraire.
- **Équilibre :** 75,1 % des observations nettoyées sont <=50k et 24,9 % >50k. Le F1 positif et la stratification sont donc importants.
- **Valeurs manquantes :** 1 836 dans workclass, 1 843 dans occupation et 583 dans native_country avant nettoyage. Ces effectifs se recouvrent ; ils ne doivent pas être additionnés comme un nombre de lignes supprimées.
- **Doublons :** 24 lignes brutes dupliquées ; nettoyage avant split. Au total, 2 422 lignes ont été retirées (valeurs manquantes et doublons), soit 7,44 %.
- **Valeurs rares :** armed-forces (9), without-pay (14), holand-netherlands (1). Elles sont conservées si valides ; leur rareté peut limiter la généralisation.
- **Valeurs extrêmes :** capital_gain et capital_loss ont une médiane nulle mais des P99 de 15 024 et 1 980. Les extrêmes de fnlwgt et des heures travaillées ne sont pas automatiquement des erreurs : pas de suppression arbitraire des valeurs valides.

Ces chiffres proviennent du fichier UCI et des sorties déjà exécutées du notebook ; les données du lien Drive du professeur ont été vérifiées et correspondent exactement aux observations UCI (voir [preuve](DATASET_PROVENANCE.md)).
