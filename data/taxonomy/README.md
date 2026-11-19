# Taxonomy data

## `esco/skills_en.csv` — not in this repository

ESCO requires accepting a licence at download time, so it is not vendored and
`data/taxonomy/esco/` is gitignored.

1. Go to <https://esco.ec.europa.eu/en/use-esco/download>
2. Select **ESCO v1.2.0 → Classification → CSV → English**
3. Place `skills_en.csv` at `data/taxonomy/esco/skills_en.csv`

`load_taxonomy()` picks it up automatically once present.

## `dev_seed_skills.csv` — ⚠ NOT ESCO, NOT REPORTABLE

A hand-authored list of ~180 common IT skills. It exists for exactly one
reason: so the pipeline and its tests run before ESCO has been downloaded.

**No number computed against this file may be reported as a result.** It is
roughly 1/75th the size of ESCO and is biased toward the skills the author
happened to think of, which would inflate precision and destroy recall in
unpredictable ways.

The code enforces the distinction rather than relying on this warning:
`Taxonomy.is_reportable` is `False` for the seed, `load_taxonomy()` logs a
warning when it falls back, and the evaluation scripts refuse to write a
results row from a non-reportable taxonomy.

## `aliases.yaml` — hand-written, used with both

Abbreviations and trade names that no taxonomy lists but real resumes use
constantly (`k8s` → `kubernetes`). Deliberately conservative: genuinely
ambiguous aliases such as bare `go` are excluded and documented in the file.
