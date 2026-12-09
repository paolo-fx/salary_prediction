# Dataset provenance verification

Checked on 2026-12-09 against the instructor's [census.csv](https://drive.google.com/file/d/1oi94gnQaAK7EM-hO4CC5GP7DV-S5UEoZ/view?usp=sharing), referenced in section 8 of the official Lab 2.

| Item | Observed value |
|---|---|
| Instructor file | census.csv |
| Size | 3,974,473 bytes |
| Instructor SHA-256 | 7f758a82ba6135555fdf24d27bdd807927e31b55dfc149f7e223790284e84252 |
| UCI raw SHA-256 recorded by original run | 5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d |
| Nonempty data records | 32,561 |

The retrieved instructor content was hashed and matched its Drive metadata.
It has the header `age, workclass, fnlgt, education, education-num, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week, native-country, salary`.
Removing that first line and restoring the original UCI file's extra terminal LF yields 3,974,305 bytes and exactly the UCI SHA-256 above. Thus all data rows and their order are byte-identical; only CSV packaging differs.

The original raw artifact, reports, and registered V3 are unchanged. The
teacher's file is not redistributed here. A local verification can be run
with `uv run python verify_teacher_dataset.py path/to/census.csv`.
The checker does not alter any source files.

